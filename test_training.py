"""Checks of the training package. The torch tests are skipped when torch is not installed."""
import json
import math
import os
import random
import re
import tempfile
import time
import unittest
import argparse
from pathlib import Path
from unittest import mock

import numpy as np

import advanced_ai
import dh_plays
import shengji_ai
import vector_encoder as ve
from shengji_bot import belief
from training import env, evaluate, matrix, monitor, runtime, selfplay, stats
from training.runtime import NetAgent, NumpyNet, blank_unused

try:
    import torch
    from training import model, train
except ImportError:
    torch = None


def _shard(game, folder, frames=6, seed=1, phase="play", labels="rollout"):
    """A small shard, produced in this process by the real worker."""
    args = type("A", (), dict(
        seed=seed, actors=["auto"], rollout="auto", others=None, minutes=5, frames=frames, game=game, phase=phase, labels=labels, worlds=8, decks=2, eps=0.1, rate=0.3,
        actions=5, shard=10 ** 6, out=str(folder)))()
    selfplay._worker(0, args)
    return sorted(Path(folder).glob("*.npz"))


class TestStatistics(unittest.TestCase):
    def test_t_quantiles(self):
        for p, df, want in ((0.975, 20, 2.0860), (0.95, 60, 1.6706), (0.995, 30, 2.7500)):
            self.assertAlmostEqual(stats.t_quantile(p, df), want, delta=0.003)

    def test_interval_coverage_and_false_positive_rate(self):
        rng = np.random.default_rng(3)
        covered = rejected = 0
        for _ in range(400):
            x = rng.standard_t(4, size=60)  # heavy tails, true mean 0
            _, _, lo, hi = stats.mean_ci(x, 0.10)
            covered += lo < 0 < hi
            rejected += stats.sign_flip_p(x, reps=1000) < 0.05
        self.assertGreater(covered / 400, 0.85)
        self.assertLess(rejected / 400, 0.09)

    def test_sample_size(self):
        self.assertEqual(stats.deals_needed(100, 10), math.ceil((1.644854 + 0.841621) ** 2 * 100))

    def test_final_error_budget(self):
        with tempfile.TemporaryDirectory() as d:
            ledger, total = Path(d) / "l.jsonl", 0.0
            for _ in range(50):
                total += evaluate.final_alpha("dh", ledger)
                with ledger.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"game": "dh"}) + "\n")
            self.assertLess(total, 0.05)
            self.assertAlmostEqual(evaluate.final_alpha("sj", ledger), 0.05 * 6 / math.pi ** 2)


class TestEnvironment(unittest.TestCase):
    def test_equal_agents_tie_on_every_deal(self):
        for game in env.GAMES:
            for seed in range(4):
                r = evaluate.play_deal((game, env.SEED_DEV + seed, 2, "auto", "auto"))
                if "void" not in r:
                    self.assertAlmostEqual(sum(r["margins"]), 0.0, places=6)

    def test_deal_depends_only_on_the_seed(self):
        for game in env.GAMES:
            a, b, c = (env.new_room(game, s) for s in (5, 5, 6))
            for r in (a, b, c):
                env.prepare(r, [env.make_agent("auto")] * 4)
            hands = [[sorted(x.alias for x in s.hand) for s in r.seats] for r in (a, b, c)]
            self.assertEqual(hands[0], hands[1])
            self.assertNotEqual(hands[0], hands[2])

    def test_saved_agents(self):
        agent = env.make_agent("@dh_champion")
        room = env.new_room("dh", 3)
        env.prepare(room, [agent] * 4)
        self.assertTrue(agent.play(room, room.current_turn))
        self.assertIn("sha256:", evaluate.fingerprint("@dh_champion"))

    def test_branches_do_not_touch_the_original(self):
        for game in env.GAMES:
            room, auto = env.new_room(game, 11), [env.make_agent("auto")] * 4
            if not env.prepare(room, auto):
                continue
            before = [[c.card_id for c in s.hand] for s in room.seats]
            env.play_out(env.clone_room(room), auto)
            self.assertEqual(before, [[c.card_id for c in s.hand] for s in room.seats])
            self.assertEqual(room.phase.value, "PLAYING")


@unittest.skipIf(torch is None, "torch is not installed")
class TestNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data, cls.net, cls.path = {}, {}, {}
        for game in env.GAMES:
            folder = Path(cls.tmp.name) / game
            folder.mkdir()
            raw = train.load(_shard(game, folder), game)
            cls.data[game] = train.to_device(raw, np.arange(len(raw["X"])), "cpu")
            torch.manual_seed(0)
            net = model.CardNet(game, "S", 0.0).eval()
            full = train.batch(cls.data[game], torch.arange(len(raw["X"])))
            model.fit_scaling(net, full)
            torch.nn.init.normal_(net.belief.weight, std=0.02)
            cls.net[game], cls.path[game] = net, str(folder / "net.npz")
            net.export(cls.path[game])
            big = model.make_net(game, "T1", 0.0).eval()
            model.fit_scaling(big, full)
            torch.nn.init.normal_(big.belief.weight, std=0.02)
            cls.net[game + "T"], cls.path[game + "T"] = big, str(folder / "big.npz")
            big.export(cls.path[game + "T"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prior_never_excludes_the_truth(self):
        for game in env.GAMES:
            b = train.batch(self.data[game], torch.arange(len(self.data[game]["X"])))
            target, live = model.belief_target(b["Y"])
            prior = model.prior_logits(b)
            self.assertGreater(prior.gather(2, target[..., None])[..., 0][live].min().item(), -1e3)
            sums = prior[live].exp().sum(1)
            self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-4))

    def test_numpy_matches_torch(self):
        for game in env.GAMES:
            room, agents = env.new_room(game, 21), [env.make_agent("auto")] * 4
            if not env.prepare(room, agents):
                continue
            fresh, cached, seen = NumpyNet(self.path[game]), NumpyNet(self.path[game]), 0
            big = NumpyNet(self.path[game + "T"])
            while room.phase.value == "PLAYING":
                s, cands = room.current_turn, env.candidates(room, room.current_turn)
                v = ve.encode_state(room, s)
                blank_unused(v, game)
                A, _ = ve.encode_actions(room, s, [[c.alias for c in p] for p in cands])
                b = {k: torch.from_numpy(x)[None].float() for k, x in v.items()}
                b["H_len"] = torch.tensor([len(v["H"])])
                b["H"] = b["H"] if len(v["H"]) else torch.zeros(1, 1, ve.H_DIM)
                b["A"], b["A_mask"] = torch.from_numpy(A)[None], torch.ones(1, len(A), dtype=torch.bool)
                with torch.no_grad():
                    want, want_big = self.net[game](b), self.net[game + "T"](b)
                got = big.forward(v, A)
                for k in ("adv", "value", "belief"):
                    np.testing.assert_allclose(got[k], want_big[k][0].numpy(), atol=2e-3)
                for got in (fresh.forward(v, A), cached.forward(v, A, key=s)):
                    np.testing.assert_allclose(got["adv"], want["adv"][0].numpy(), atol=2e-3)
                    np.testing.assert_allclose(got["value"], want["value"][0].numpy(), atol=2e-3)
                    np.testing.assert_allclose(got["belief"], want["belief"][0].numpy(), atol=2e-3)
                seen += 1
                env.submit(room, s, agents[s].play(room, s))
            self.assertGreater(seen, 40)

    def test_suit_permutation_is_consistent(self):
        b = train.batch(self.data["sj"], torch.arange(len(self.data["sj"]["X"])))
        perm = (2, 0, 3, 1)
        inverse = tuple(perm.index(k) for k in range(4))
        back = model.permute_suits(model.permute_suits(b, perm), inverse)
        for k in b:
            self.assertTrue(torch.equal(b[k], back[k]), k)
        moved = model.permute_suits(b, perm)
        cards = [13 * perm[k // 13] + k % 13 for k in range(52)] + [52, 53]
        self.assertTrue(torch.allclose(model.prior_logits(moved), model.prior_logits(b)[:, cards], atol=1e-3))

    def test_net_agent_plays_legal_frames(self):
        for game in env.GAMES:
            r = evaluate.play_deal((game, env.SEED_DEV + 1, 2, f"net:{self.path[game]}?risk=0.5", "auto"))
            self.assertNotIn("illegal", r)

    def test_belief_guides_the_sampled_hands(self):
        room, auto = env.new_room("sj", 8), env.make_agent("auto")
        self.assertTrue(env.prepare(room, [auto] * 4))
        for _ in range(21):
            env.submit(room, room.current_turn, auto.play(room, room.current_turn))
        seat, meta = room.current_turn, shengji_ai._card_meta_table(room.trump_suit, room.trump_rank)
        view = advanced_ai.clone_sj_view_for_ai(room, seat)
        next_seat, rng = (seat + 1) % 4, random.Random(0)
        for alias in ("9C", "9H"):
            logits = np.zeros((ve.N_CARDS, 10))
            logits[ve.CARD_ROW[alias], [0, runtime.PAIR_CLASS[0, 0]]] = 9.0  # all unseen copies are with the next seat
            ctx = belief._build_belief_context(view, seat, meta)
            runtime.apply_belief(ctx, seat, logits)
            found = []
            for _ in range(40):
                hands, _ = belief._allocate(ctx, rng)
                self.assertEqual([len(h) for h in hands], [len(s.hand) for s in room.seats])
                found.append([sum(c[4] == alias for c in h) for h in hands])
            others = [s for s in range(4) if s not in (seat, next_seat)]
            self.assertGreater(sum(f[next_seat] for f in found), 5 * sum(f[s] for f in found for s in others))

    def test_blend_prepares_like_the_game_ai(self):
        """Before the first trick a blend must act exactly like the AI it is compared with, or matches do not measure the network."""
        for game, module in (("dh", "dh_ai_v2"), ("sj", "shengji_ai_v8")):
            blend, plain, log = env.make_agent(f"blend:{self.path[game]}"), env.make_agent(f"module:{module}"), []
            for agent in (blend, plain):
                room = env.new_room(game, 57, 2)
                log.append([])
                env.prepare(room, [agent] * 4, lambda room, s, ids: log[-1].append(list(ids)) or ids)
                log[-1].append([sorted(c.card_id for c in x.hand) for x in room.seats])
            self.assertEqual(*log)
            for step in ("trade", "expose") if game == "dh" else ("call", "bury"):
                self.assertIsNot(getattr(type(blend), step), getattr(env.Agent, step))

    def test_blend_without_the_network_is_the_ai(self):
        """The search drops weak plays early. Comparing their scores with the others afterwards once cost the sj networks 0.1-0.2 levels."""
        auto = env.make_agent("auto")
        for wide, module in (("0", "shengji_ai_v8"), ("1", "shengji_ai_v9"), ("v10", "shengji_ai_v10")):
            blend = env.make_agent(f"blend:{self.path['sj']}?w=0&belief=0&iters=120&wide={wide}")
            plain, room = env.make_agent(f"module:{module}?iters=120"), env.new_room("sj", 35)
            self.assertTrue(env.prepare(room, [auto] * 4))
            turn = 0
            while room.phase.value == "PLAYING":
                s, turn = room.current_turn, turn + 1
                if turn % 5 == 0:
                    self.assertEqual(sorted(blend.play(room, s)), sorted(plain.play(room, s)))
                env.submit(room, s, auto.play(room, s))
            self.assertGreater(turn, 40)

    def test_blend_sees_no_hidden_card(self):
        for game, budget in (("dh", "worlds=8"), ("sj", "iters=16")):
            room, auto = env.new_room(game, 33), env.make_agent("auto")
            self.assertTrue(env.prepare(room, [auto] * 4))
            blend, swapped = env.make_agent(f"blend:{self.path[game]}?{budget}"), 0
            for _ in range(24):
                s = room.current_turn
                ids, a, b = blend.play(room, s), room.seats[(s + 1) % 4], room.seats[(s + 2) % 4]
                if a.hand and len(a.hand) == len(b.hand) and not (a.exposed_cards or b.exposed_cards if game == "dh" else False):
                    a.hand, b.hand = b.hand, a.hand
                    self.assertEqual(blend.play(room, s), ids)
                    a.hand, b.hand = b.hand, a.hand
                    swapped += 1
                env.submit(room, s, auto.play(room, s))
            self.assertGreater(swapped, 5)

    def test_net_agent_sees_no_hidden_card(self):
        room, agents = env.new_room("dh", 31), [env.make_agent("auto")] * 4
        env.prepare(room, agents)
        for _ in range(30):
            env.submit(room, room.current_turn, agents[0].play(room, room.current_turn))
        s = room.current_turn
        agent = NetAgent(self.path["dh"])
        first = agent.scores(room, s, env.candidates(room, s))
        a, b = room.seats[(s + 1) % 4], room.seats[(s + 2) % 4]
        n = min(len(a.hand), len(b.hand))
        a.hand[:n], b.hand[:n] = b.hand[:n], a.hand[:n]
        np.testing.assert_array_equal(first, agent.scores(room, s, env.candidates(room, s)))

    def test_transformer_ignores_padding_and_other_candidates(self):
        b = train.batch(self.data["dh"], torch.arange(16))
        net = self.net["dhT"]
        with torch.no_grad():
            full = net(b)
            b["H"] = torch.cat([b["H"], torch.ones(16, 7, ve.H_DIM)], 1)
            padded = net(b)
            b["A"] = b["A"].clone()
            b["A"][:, 1:] = 5.0
            changed = net(b)
        for k in ("value", "adv", "belief"):
            self.assertTrue(torch.allclose(full[k], padded[k], atol=1e-4), k)
        self.assertTrue(torch.allclose(full["adv"][:, 0], changed["adv"][:, 0], atol=1e-4))

    def test_losses_are_finite_and_fit_a_batch(self):
        for game in env.GAMES:
            torch.manual_seed(0)
            net = model.CardNet(game, "S", 0.0)
            b = train.batch(self.data[game], torch.arange(min(64, len(self.data[game]["X"]))))
            model.fit_scaling(net, b)
            opt = torch.optim.Adam(net.parameters(), 3e-3)
            start = model.losses(net, b)
            self.assertAlmostEqual(start["belief"].item(), start["prior_nll"].item(), places=3)
            for _ in range(150):
                part = model.losses(net, b)
                opt.zero_grad()
                (part["adv"] + part["belief"]).backward()
                opt.step()
            self.assertLess(part["adv"].item(), 0.5 * part["adv_null"].item())
            self.assertLess(part["belief"].item(), start["belief"].item())


class TestSetup(unittest.TestCase):
    """Exposures (dh) and trump calls (sj)."""

    def test_options_are_exactly_the_legal_ones(self):
        for game in env.GAMES:
            seen, auto = 0, [env.make_agent("auto")] * 4

            def check(room, seat, ids):
                nonlocal seen
                options = env.setup_options(room, seat)
                names = [tuple(sorted(c.alias for c in p)) for p in options]
                self.assertEqual(names[0], ())
                self.assertEqual(len(set(names)), len(names))
                hand = {c.card_id: c.alias for c in room.seats[seat].hand}
                self.assertIn(tuple(sorted(hand[i] for i in ids)), names)
                legal = ve.encode_actions(room, seat, names)[1]
                self.assertTrue(legal[1:].all())
                if game == "sj":  # nothing legal is missing
                    faces = sorted(set(hand.values()))
                    every = [(a,) for a in faces] + [(a, a) for a in faces]
                    self.assertEqual(int(ve.encode_actions(room, seat, every)[1].sum()), len(names) - 1)
                seen += len(names) > 1
                return ids

            for seed in range(8):
                env.prepare(env.new_room(game, seed), auto, check)
            self.assertGreater(seen, 8)

    def test_labels_and_agent(self):
        for game in env.GAMES:
            with tempfile.TemporaryDirectory() as d:
                files = _shard(game, d, phase="setup", frames=4)
                with np.load(files[0]) as f:
                    self.assertEqual(int(f["K"].sum()), len(f["A"]))
                    self.assertEqual(len(f["A"]), len(f["R"]))
                    # The first option is the rule's own: its result is that of the undisturbed frame.
                    first = {int(s): r for s, r in zip(f["seed"][::-1], f["R"][np.r_[0, np.cumsum(f["K"])[:-1]]][::-1])}
                    self.assertTrue(np.isfinite(f["R"]).all() and first)
                if torch is None:
                    continue
                torch.manual_seed(0)
                net = model.CardNet(game, "S", 0.0)
                raw = train.load(files, game)
                model.fit_scaling(net, train.batch(train.to_device(raw, np.arange(len(raw["X"])), "cpu"), torch.arange(len(raw["X"]))))
                net.export(str(Path(d) / "s.npz"))
                always, never = (env.make_agent(f"setup:{Path(d) / 's.npz'}?gate={g}&play=auto") for g in ("-1e9", "1e9"))
                changed = 0
                for seed in range(6):
                    logs = []
                    for agent in (env.make_agent("auto"), never, always):
                        room = env.new_room(game, seed)
                        env.prepare(room, [agent] * 4)  # raises on an illegal exposure or call
                        logs.append([(e["type"], e["seat"], tuple(e["aliases"])) for e in room.public_log])
                    self.assertEqual(logs[0], logs[1])
                    changed += logs[0] != logs[2]
                self.assertGreater(changed, 0)


class TestScoredSearch(unittest.TestCase):
    def test_recording_does_not_change_the_search(self):
        from training.scored_search import ScoredSearch
        for game in env.GAMES:
            search, plain, auto, n = ScoredSearch(game), env.make_agent(
                {"dh": "module:dh_ai_v2?worlds=8", "sj": "module:shengji_ai_v8?iters=16"}[game]), env.make_agent("auto"), 0
            room = env.new_room(game, 5)
            self.assertTrue(env.prepare(room, [auto] * 4))
            while room.phase.value == "PLAYING":
                s = room.current_turn
                ids, found = search(room, s, worlds=8, iters=16)
                with mock.patch.object(advanced_ai, "_dh_distinct_legal_plays", dh_plays.legal_plays):  # labels compare every legal play
                    self.assertEqual(sorted(ids), sorted(plain.play(room, s)))
                if found and game == "dh":
                    self.assertEqual(sorted(c.card_id for c in max(found, key=lambda x: x[1])[0]), sorted(ids))
                n += len(found) > 1
                env.submit(room, s, auto.play(room, s))
            self.assertGreater(n, 5)

    def test_prior_shifts_the_results(self):
        """A bonus moves the score of its play by exactly that much, and a large one decides."""
        from training.scored_search import ScoredSearch
        search, auto, room = ScoredSearch("sj", "v10"), env.make_agent("auto"), env.new_room("sj", 6)
        self.assertTrue(env.prepare(room, [auto] * 4))
        for _ in range(40):
            s, name = room.current_turn, lambda p: sorted(c.alias for c in p)
            _, plain = search(room, s, iters=20, race=False)  # five deals: before any play can be dropped
            if len(plain) > 1 and len(room.seats[s].hand) > 3:
                liked = name(min(plain, key=lambda x: x[1])[0])
                bonus = lambda plays: [20.0 * (name(p) == liked) for p in plays]
                ids, moved = search(room, s, iters=20, race=False, prior=bonus)
                self.assertEqual(sorted(c.alias for c in room.seats[s].hand if c.card_id in ids), liked)
                for (p, x), (q, y) in zip(plain, moved):
                    self.assertEqual(name(p), name(q))
                    self.assertAlmostEqual(y - x, 20.0 * (name(p) == liked), places=6)
            env.submit(room, s, auto.play(room, s))

    def test_prior_worth_some_deals_fades(self):
        """An opinion worth 30 deals moves the average of n deals by 30/n of its size."""
        from training.scored_search import ScoredSearch
        search, auto, room = ScoredSearch("sj", "v10"), env.make_agent("auto"), env.new_room("sj", 6)
        self.assertTrue(env.prepare(room, [auto] * 4))
        while len(search.plays(room, room.current_turn)) < 4:
            env.submit(room, room.current_turn, auto.play(room, room.current_turn))
        s, name = room.current_turn, lambda p: sorted(c.alias for c in p)
        likes = lambda plays: [float(i % 2) for i, _ in enumerate(plays)]
        for n in (3, 5):  # with four plays or more, 4 * n iterations are n deals
            _, plain = search(room, s, iters=4 * n, race=False)
            _, moved = search(room, s, iters=4 * n, race=False, prior=likes, prior_deals=30)
            best = max(moved, key=lambda x: x[1])
            self.assertAlmostEqual(best[1] - next(x for p, x in plain if name(p) == name(best[0])), 30 / n, places=6)

    def test_search_labels(self):
        for game in env.GAMES:
            with tempfile.TemporaryDirectory() as d, np.load(_shard(game, d, frames=1, labels="search")[0]) as f:
                self.assertGreater(len(f["K"]), 3)
                self.assertTrue(np.isfinite(f["R"]).all() and f["R"][:, 0].any() and not f["R"][:, 1:].any())


class TestTieBreak(unittest.TestCase):
    def test_points_decide_only_equal_levels(self):
        levels, points = [1.0] * 10 + [0.0] * 10 + [-1.0] * 10, [-50.0] * 10 + [5.0] * 10 + [50.0] * 10
        plain, tied = stats.summarize(levels, 0.1), stats.summarize(levels, 0.1, points)
        self.assertEqual(plain["margin"], tied["margin"])
        self.assertAlmostEqual(plain["deal_win_rate"], 0.5)
        self.assertAlmostEqual(tied["deal_win_rate"], 2 / 3)


class MonitorTest(unittest.TestCase):
    def test_running_evaluation_shows_its_deals(self):
        with tempfile.TemporaryDirectory() as d:
            state = monitor.State(argparse.Namespace(live=None, runs=[], data=[], results=[d]))
            argv = "python -m training.evaluate --game dh --a fast --b auto --deals 10".split() + ["--out", d + "/x.json"]
            evaluate.report(d + "/x.json", 4, 10)
            t = state.task("本机", 60, argv, [], {})
            self.assertEqual((t["done"], t["total"], t["limit"]), (4, 10, 150))
            evaluate.report(d + "/x.json", 10, 10)
            self.assertNotIn("done", state.task("本机", 60, argv, [], {}))

    def test_announced_programs_are_shown_while_they_run(self):
        with tempfile.TemporaryDirectory() as d:
            for name, pid in (("mine", os.getpid()), ("ended", 2 ** 22 + 12345)):
                job = {"pid": pid, "started": time.time() - 60, "title": name, "game": "sj", "minutes": 5}
                Path(d, name + ".json").write_text(json.dumps(job), encoding="utf-8")
            jobs = monitor.noted_jobs(Path(d))
        self.assertEqual([j["title"] for j in jobs], ["mine"])
        self.assertEqual(jobs[0]["limit"], 300)
        self.assertAlmostEqual(jobs[0]["elapsed"], 60, delta=5)

    def test_ranking_links_agents_through_common_opponents(self):
        def match(margin):
            return {"deals": {i: margin + (-1) ** i for i in range(50)}, "points": [(0.0, 50)], "ms": {n: 1.0 for n in "abcxy"}}
        found = monitor.rank({("b", "a"): match(10.0), ("c", "b"): match(5.0), ("x", "y"): match(99.0)}, "a")  # x and y met nobody else
        self.assertEqual([(r["name"], round(r["margin"], 6), r["direct"]) for r in found["rows"]], [("c", 15.0, False), ("b", 10.0, True)])
        self.assertAlmostEqual(found["rows"][0]["se"], 2 ** 0.5 * found["rows"][1]["se"])

    def test_version_path_adds_up_the_steps(self):
        match = lambda a, b, margin: {"a": a, "b": b, "margin": margin, "se": 3.0, "deals": 100}
        path = monitor.version_path({"unit": "", "versions": [{"name": "1"}, {"name": "2", "after": "1"}, {"name": "3", "after": "2"}],
                                     "matches": [match("2", "1", 10.0), match("x", "1", 25.0), match("3", "x", 5.0)]})["versions"]
        self.assertEqual([round(v["total"]["margin"], 6) for v in path], [0, 10, 30])
        self.assertEqual([(round(v["step"]["margin"], 6), v["step"]["met"]) for v in path[1:]], [(10, 100), (20, 0)])  # 3 never met 2
        self.assertAlmostEqual(path[2]["step"]["se"], 3 * 3 ** 0.5)

    def test_direct_matches_replace_added_steps(self):
        rows = [{"a": a, "b": b, "seed": i, "margin": m + (-1) ** i} for i in range(20) for a, b, m in (("2", "1", 10), ("2", "3", -20), ("3", "1", 12))]
        table = matrix.table(rows + [{"a": "2", "b": "1", "seed": 99, "void": True}], ["1", "2", "3"])
        self.assertEqual({(c["a"], c["b"]): (c["margin"], c["deals"]) for c in table["cells"]}, {("2", "1"): (10, 20), ("3", "2"): (20, 20), ("3", "1"): (12, 20)})
        self.assertEqual([table["chain"][k]["margin"] for k in ("sum", "direct", "gap")], [30, 12, -18])
        game = {"unit": "", "versions": [{"name": "1"}, {"name": "2", "after": "1"}, {"name": "3", "after": "2"}], "matches": []}
        path = monitor.version_path(game, table)
        self.assertEqual([v["total"]["margin"] for v in path["versions"]], [0, 10, 12])
        self.assertEqual([v["step"]["margin"] for v in path["versions"][1:]], [10, 20])
        late = matrix.table(rows + [{"a": "4", "b": b, "seed": i, "margin": m + (-1) ** i} for i in range(20) for b, m in (("3", 5), ("2", 21))], ["1", "2", "3", "4"])
        self.assertEqual((late["chain"]["first"], late["chain"]["sum"]["margin"], late["chain"]["direct"]["margin"]), ("2", 25, 21))
        path = monitor.version_path(game | {"versions": game["versions"] + [{"name": "4", "after": "3"}]}, late)  # 4 skipped the oldest version
        last = path["versions"][-1]
        self.assertEqual((path["estimated"], last["step"]["margin"], "deals" in last["total"]), (False, 5, False))
        self.assertTrue(12 + 5 < last["total"]["margin"] < 10 + 21)
        few = matrix.table(rows[:30], ["1", "2", "3"])  # 10 deals each: too few to use
        self.assertTrue(monitor.version_path(game | {"matches": [{"a": "2", "b": "1", "margin": 5.0, "se": 1.0, "deals": 9}, {"a": "3", "b": "2", "margin": 5.0, "se": 1.0, "deals": 9}]}, few)["estimated"])

    def test_running_round_robin_shows_its_games(self):
        with tempfile.TemporaryDirectory() as d:
            state = monitor.State(argparse.Namespace(live=None, runs=[], data=[], results=[], matrix=d))
            argv = f"python -m training.matrix --game sj --sec 0.6 --deals 10 --offset 7 --out {d}".split()
            evaluate.report(d + "/sj_7.jsonl", 30, 150)
            t, few = state.task("本机", 60, argv, [], {}), state.task("本机", 60, argv + ["--versions", "v6", "v8", "x=fast"], [], {})
            every = state.task("本机", 60, argv + ["--past", "0"], [], {})
            n = len(state.versions["sj"]["versions"])
            self.assertEqual((t["done"], t["total"], few["total"], every["total"]), (30, 150, 30, 10 * n * (n - 1) // 2))

    def test_a_new_version_meets_at_most_five_older_ones_in_shengji(self):
        names = [str(i) for i in range(9)]
        self.assertEqual(matrix.newest("sj", names), names[-6:])
        self.assertEqual(matrix.newest("sj", names[:4]), names[:4])
        self.assertEqual([matrix.newest("sj", names, 0), matrix.newest("dh", names), matrix.newest("dh", names, 2)], [names, names, names[-3:]])

    def test_history_ends_with_the_ai_the_game_uses(self):
        root = Path(monitor.__file__).resolve().parent.parent
        source, best = (root / "advanced_ai.py").read_text(encoding="utf-8"), monitor.read_json(monitor.HERE / "agents.json", {})
        for game, variable in (("dh", "DH_BOT_VERSION"), ("sj", "SHENGJI_BOT_VERSION")):
            history = monitor.read_json(monitor.HERE / "versions.json", {})[game]
            now, names = [v for v in history["versions"] if v.get("now")], [v["name"] for v in history["versions"]]
            self.assertEqual([v["env"] for v in now], re.findall(variable + r'", "(\w+)"', source))
            self.assertIn(best[game + "_best"], now[0]["specs"])
            self.assertTrue(all(v["after"] in names[:i] for i, v in enumerate(history["versions"]) if i))
            self.assertGreater(monitor.version_path(history)["versions"][names.index(now[0]["name"])]["total"]["margin"], 0)

    def test_results_use_the_names_of_the_history(self):
        state = monitor.State(argparse.Namespace(live=None, runs=[], data=[], results=[]))
        name = lambda game, a, b="auto": state.side({"game": game, "a": a, "b": b}, "a")
        self.assertEqual([name("dh", "@dh_best"), name("dh", "module:dh_ai_v4?worlds=1600"), name("dh", "current")], ["v5", "v4（每步最多 1,600 副）", "v1"])
        self.assertEqual(name("sj", "@sj_best?sec=1", "@sj_classic?sec=1.0"), "v16")
        self.assertEqual(name("sj", "@sj_classic?sec=1", "@sj_classic?sec=2"), "v15 传统版（每步 1 秒）")  # the time is the difference


if __name__ == "__main__":
    unittest.main()
