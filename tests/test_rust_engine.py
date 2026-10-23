"""Differential tests: Rust engine (checkers_rs) against the Python reference."""

import random
from pathlib import Path

import neat
import pytest

checkers_rs = pytest.importorskip("checkers_rs")

from ai.arena import pair_opening_tasks, play_task  # noqa: E402
from ai.features import encode  # noqa: E402
from ai.ladder import load_neat_config, neat_spec  # noqa: E402
from ai.openings import get_validation_openings  # noqa: E402
from ai.rust_backend import network_agent, play_task_rust, pos_tuple  # noqa: E402
from ai.search import Searcher, benchmark_eval  # noqa: E402
from ai.value_net import ValueNetwork  # noqa: E402
from checkers.bitboard import Position  # noqa: E402
from checkers.game import CheckersGame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [ROOT / "configs" / "phase0b_neat.txt",
           ROOT / "configs" / "phase0_fixed_nonlinear.txt",
           ROOT / "neat_value_config.txt"]
KNOWN_PERFT = {1: 7, 2: 49, 3: 302, 4: 1469, 5: 7361, 6: 36768, 7: 179740,
               8: 845931, 9: 3963680, 10: 18391564}


def random_games(n_games, seed, max_len=120):
    """Yield (position, hash_history) states from random playouts."""
    rng = random.Random(seed)
    for _ in range(n_games):
        game = CheckersGame()
        for _ in range(rng.randint(0, max_len)):
            if game.is_game_over():
                break
            yield game.position, list(game.hash_history)
            game.make_engine_move(rng.choice(game.engine_moves()))


def genomes(config_path, n, seed, mutations=0):
    random.seed(seed)
    config = load_neat_config(str(config_path), fresh=True)
    pop = list(neat.Population(config).population.values())[:n]
    for genome in pop:
        for _ in range(mutations):
            genome.mutate(config.genome_config)
    return config, pop


def test_perft_matches_published_values():
    start = pos_tuple(Position.initial())
    for depth, expected in KNOWN_PERFT.items():
        assert checkers_rs.perft(start, depth) == expected, depth


def test_movegen_hash_and_apply_match_python():
    states = 0
    for pos, _ in random_games(150, seed=1, max_len=200):
        t = pos_tuple(pos)
        assert checkers_rs.position_hash(t) == pos.hash
        py_moves = [(m.fr, m.to, m.cap, list(m.path)) for m in pos.legal_moves()]
        assert checkers_rs.legal_moves(t) == py_moves
        for m in pos.legal_moves():
            child = pos.apply(m)
            assert checkers_rs.apply_move(t, m.fr, m.to, m.cap) == (
                child.m1, child.k1, child.m2, child.k2, child.turn, child.hmc, child.hash)
        assert checkers_rs.encode(t) == encode(pos)
        states += 1
    assert states > 3000


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda p: p.name)
def test_network_value_matches_python(config_path):
    # Rust sums with independent partial sums, Python with compensated sum():
    # equal up to rounding.
    config, pop = genomes(config_path, 8, seed=3, mutations=25)
    positions = [p for p, _ in random_games(20, seed=4)][:300]
    for genome in pop:
        py_net = ValueNetwork(genome, config)
        rs = network_agent(genome, config, depth=1)
        for pos in positions:
            assert rs.static_value(pos_tuple(pos)) == pytest.approx(py_net.value(pos),
                                                                   rel=0, abs=1e-12)


def test_benchmark_eval_matches():
    agent = checkers_rs.Agent.benchmark(1)
    for pos, _ in random_games(20, seed=5):
        assert agent.static_value(pos_tuple(pos)) == benchmark_eval(pos)


def python_root_value(eval_fn, pos, history, depth):
    searcher = Searcher(eval_fn, depth=depth)
    searcher._rep = {}
    for h in history[:-1]:
        searcher._rep[h] = searcher._rep.get(h, 0) + 1
    searcher._rep[pos.hash] = searcher._rep.get(pos.hash, 0) + 1
    return max(-searcher._negamax(pos.apply(m), depth - 1, -float("inf"),
                                  float("inf"), 1) for m in pos.legal_moves())


def test_search_values_match_python():
    config, pop = genomes(CONFIGS[0], 2, seed=6, mutations=15)
    evaluators = [(benchmark_eval, checkers_rs.Agent.benchmark(1))]
    evaluators += [(ValueNetwork(g, config).evaluate, network_agent(g, config, 1)) for g in pop]
    states = [s for s in random_games(12, seed=7, max_len=90) if s[0].legal_moves()]
    rng = random.Random(8)
    checked = 0
    for pos, history in rng.sample(states, 40):
        for py_eval, rs_agent in evaluators:
            for depth in (1, 2, 3):
                expected = python_root_value(py_eval, pos, history, depth)
                assert rs_agent.root_value(pos_tuple(pos), history, depth) == pytest.approx(
                    expected, rel=0, abs=1e-9)
                checked += 1
    assert checked == 40 * len(evaluators) * 3


def test_best_move_is_a_root_maximizer():
    agent = checkers_rs.Agent.benchmark(4)
    for pos, history in list(random_games(4, seed=9, max_len=60))[::7]:
        (mv, nodes, evals), = [agent.best_move(pos_tuple(pos), history, 11)]
        if len(pos.legal_moves()) < 2:
            continue
        child = next(m for m in pos.legal_moves() if (m.fr, m.to, m.cap) == mv[:3])
        best = python_root_value(benchmark_eval, pos, history, 4)
        searcher = Searcher(benchmark_eval, depth=4)
        searcher._rep = {h: history[:-1].count(h) for h in set(history[:-1])}
        searcher._rep[pos.hash] = searcher._rep.get(pos.hash, 0) + 1
        value = -searcher._negamax(pos.apply(child), 3, -float("inf"), float("inf"), 1)
        assert value == best and nodes > 0 and evals > 0


def test_rust_games_replay_legally_under_python_rules():
    config, pop = genomes(CONFIGS[0], 2, seed=10, mutations=10)
    specs = [("random",), ("material", 2), neat_spec(pop[0], str(CONFIGS[0]), 2),
             neat_spec(pop[1], str(CONFIGS[0]), 3)]
    openings = get_validation_openings(3)
    reasons = set()
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        for task in pair_opening_tasks(specs[a], specs[b], openings, base_seed=a * 7 + b,
                                       max_plies=150, meta={"a": a, "b": b}):
            rec = play_task_rust(task)
            game = CheckersGame()
            for m in rec["moves"]:
                mv = next(x for x in game.engine_moves()
                          if (x.fr, x.to, x.cap, list(x.path)) ==
                          (m["fr"], m["to"], m["cap"], m["path"]))
                game.make_engine_move(mv)
            fp = rec["final_position"]
            assert (game.position.m1, game.position.k1, game.position.m2,
                    game.position.k2, game.position.turn, game.position.hash) == (
                fp["m1"], fp["k1"], fp["m2"], fp["k2"], fp["turn"], fp["hash"])
            assert rec["plies"] == len(game.move_history)
            expected_winner = game.get_winner()
            assert rec["winner"] == (0 if expected_winner is None else expected_winner)
            reason = game.draw_reason() or ("natural" if expected_winner is not None
                                            else "max_plies")
            assert rec["reason"] == reason
            reasons.add(reason)
            py_rec = play_task(task)
            assert set(py_rec) <= set(rec) and rec["meta"] == py_rec["meta"]
    assert "natural" in reasons


def test_expert_agent_is_available_and_colour_symmetric():
    from ai.rust_backend import make_rust_agent

    agent = make_rust_agent(("expert", 2))
    assert agent.static_value(pos_tuple(Position.initial())) == 0.0
    for pos, history in random_games(5, seed=12):
        mirrored = Position(_rev(pos.m2), _rev(pos.k2), _rev(pos.m1), _rev(pos.k1),
                            turn=3 - pos.turn)
        assert agent.static_value(pos_tuple(pos)) == agent.static_value(pos_tuple(mirrored))
        if len(pos.legal_moves()) > 1:  # a forced move returns without searching
            mv, nodes, _ = agent.best_move(pos_tuple(pos), history, 1)
            assert mv is not None and nodes > 0


def _rev(mask):
    return int(f"{mask:032b}"[::-1], 2)
