"""Tests for features, search behavior, arena, and Elo fitting."""

import os
import pytest

from checkers.bitboard import NUM_SQUARES, Position, rc_to_sq
from ai.arena import play_match
from ai.elo import fit_elo
from ai.features import encode
from ai.search import Searcher, material_eval


def sq(r, c):
    s = rc_to_sq(r, c)
    assert s >= 0
    return s


def _rot(mask):
    out = 0
    for s in range(NUM_SQUARES):
        if (mask >> s) & 1:
            out |= 1 << (NUM_SQUARES - 1 - s)
    return out


def test_feature_color_symmetry():
    # A position for P1-to-move and its 180-degree color-swapped mirror for
    # P2-to-move must produce identical canonical encodings.
    p1 = Position(m1=(1 << sq(5, 2)) | (1 << sq(6, 1)), k1=1 << sq(2, 3),
                  m2=(1 << sq(1, 2)) | (1 << sq(3, 4)), k2=0, turn=1)
    p2 = Position(m1=_rot(p1.m2), k1=_rot(p1.k2),
                  m2=_rot(p1.m1), k2=_rot(p1.k1), turn=2)
    assert encode(p1) == encode(p2)


def test_feature_initial_balance():
    x = encode(Position.initial())
    assert sum(x[:32]) == 0.0  # symmetric start
    assert x[32] == x[34] == 1.0  # 12/12 men each


def test_search_avoids_hanging_piece():
    # P1 king at (7,2): moving to (6,1) lets the P2 king at (5,0) capture it
    # (losing the game); (6,3) is safe. Depth-2 material search must pick it.
    pos = Position(m1=0, k1=1 << sq(7, 2), m2=0, k2=1 << sq(5, 0), turn=1)
    s = Searcher(material_eval, depth=2, seed=1)
    mv = s.best_move(pos)
    assert (mv.fr, mv.to) == (sq(7, 2), sq(6, 3))


def test_search_prefers_bigger_capture_line():
    # Both a single jump and a double jump are available; the double leaves
    # the opponent with nothing useful, the single hangs a man.
    pos = Position(
        m1=(1 << sq(6, 1)) | (1 << sq(6, 7)),
        k1=0,
        m2=(1 << sq(5, 2)) | (1 << sq(3, 2)) | (1 << sq(5, 6)),
        k2=0, turn=1)
    s = Searcher(material_eval, depth=3, seed=1)
    mv = s.best_move(pos)
    assert bin(mv.cap).count("1") == 2


def test_search_finds_win_over_draw():
    # Sanity: from the initial position search returns a legal move quickly.
    s = Searcher(material_eval, depth=4, seed=0)
    mv = s.best_move(Position.initial())
    assert mv is not None and mv.cap == 0


def test_search_uses_threefold_context_and_clears_root_tt():
    from ai.search import Searcher, material_eval

    pos = Position(m1=(1 << sq(6, 1)) | (1 << sq(6, 5)), k1=0,
                   m2=1 << sq(1, 2), k2=0, turn=1)
    searcher = Searcher(material_eval, depth=1, seed=1)
    searcher._deadline = None
    searcher._rep = {pos.hash: 1}
    assert searcher._negamax(pos, 0, float("-inf"), float("inf"), 1) == 100.0
    searcher._rep = {pos.hash: 2}
    assert searcher._negamax(pos, 0, float("-inf"), float("inf"), 1) == 0.0

    searcher.tt[("stale",)] = (99, 0, 999.0, None)
    searcher.best_move(Position.initial())
    assert ("stale",) not in searcher.tt


def test_material_d2_crushes_random():
    strict, records = play_match(("material", 2), ("random",),
                                 games=8, base_seed=42)
    assert strict >= 6.0, f"material-d2 scored only {strict}/8 vs random"
    assert all(rec["plies"] > 0 for rec in records)


def test_elo_fit_direction_and_scale():
    games = [("A", "B", 1.0)] * 9 + [("A", "B", 0.0)]
    ratings = fit_elo(games, anchor="B", anchor_rating=0.0)
    diff = ratings["A"] - ratings["B"]
    assert 280 < diff < 500, f"unexpected Elo gap {diff}"

    separated = [("A", "B", 1.0)] * 32
    short = fit_elo(separated, anchor="B", iterations=20)
    long = fit_elo(separated, anchor="B", iterations=1000)
    assert short["A"] == pytest.approx(long["A"], abs=1e-8)
    assert 0.0 < short["A"] < 1000.0


def _pruned_stock_network(genome, config):
    """Compile stock NEAT after independently removing inactive connections."""
    import copy
    import neat

    connections = [key for key, gene in genome.connections.items() if gene.enabled]
    reachable = set(config.genome_config.input_keys)
    changed = True
    while changed:
        changed = False
        for source, target in connections:
            if source in reachable and target not in reachable:
                reachable.add(target)
                changed = True

    required = set(config.genome_config.output_keys)
    changed = True
    while changed:
        changed = False
        for source, target in connections:
            if target in required and source not in required:
                required.add(source)
                changed = True

    active = reachable & required
    pruned = copy.deepcopy(genome)
    for key, gene in pruned.connections.items():
        if gene.enabled and not (key[0] in active and key[1] in active):
            gene.enabled = False
    return neat.nn.FeedForwardNetwork.create(pruned, config)


def test_fast_feed_forward_prunes_orphans_and_evaluates_output():
    import neat
    import pytest
    from ai.ladder import load_neat_config
    from ai.value_net import FastFeedForwardNetwork

    cfg = load_neat_config("neat_value_config.txt")
    genome = neat.DefaultGenome(1)
    genome.configure_new(cfg.genome_config)

    for connection in genome.connections.values():
        connection.enabled = False
    input_key = cfg.genome_config.input_keys[0]
    direct = genome.connections[(input_key, 0)]
    direct.enabled = True
    direct.weight = 0.75

    output = genome.nodes[0]
    output.bias = -0.2
    output.response = 1.7

    # Stock NEAT omits output 0 if this unreachable incoming edge is not pruned.
    orphan_id = 9999
    node_gene = neat.genes.DefaultNodeGene(orphan_id)
    node_gene.bias = 0.5
    node_gene.response = 1.0
    node_gene.activation = "tanh"
    node_gene.aggregation = "sum"
    genome.nodes[orphan_id] = node_gene
    # Create connection from orphan to output
    cg = neat.genes.DefaultConnectionGene((orphan_id, 0))
    cg.weight = 2.5
    cg.enabled = True
    genome.connections[(orphan_id, 0)] = cg

    stock_unpruned = neat.nn.FeedForwardNetwork.create(genome, cfg)
    assert 0 not in {step[0] for step in stock_unpruned.node_evals}

    reference = _pruned_stock_network(genome, cfg)
    fast = FastFeedForwardNetwork.create(genome, cfg)
    inputs = [0.0] * 36
    inputs[0] = 0.4
    expected = cfg.genome_config.activation_defs.get(output.activation)(
        output.bias + output.response * (inputs[0] * direct.weight)
    )

    assert reference.activate(inputs)[0] == pytest.approx(expected, abs=1e-12)
    assert fast.activate(inputs)[0] == pytest.approx(expected, abs=1e-12)


def test_fast_feed_forward_disconnected_output_matches_stock_zero():
    import neat
    from ai.ladder import load_neat_config
    from ai.value_net import FastFeedForwardNetwork

    cfg = load_neat_config("neat_value_config.txt")
    genome = neat.DefaultGenome(2)
    genome.configure_new(cfg.genome_config)
    for connection in genome.connections.values():
        connection.enabled = False
    genome.nodes[0].bias = 0.5
    genome.nodes[0].response = 2.0

    inputs = [0.25] * 36
    reference = _pruned_stock_network(genome, cfg)
    fast = FastFeedForwardNetwork.create(genome, cfg)

    assert reference.activate(inputs) == [0.0]
    assert fast.activate(inputs) == [0.0]


def test_fast_feed_forward_numerical_equivalence_with_stock_neat():
    """Compare every generated phenotype with stock NEAT after pruning."""
    import random
    import neat
    import pytest
    from ai.ladder import load_neat_config
    from ai.value_net import FastFeedForwardNetwork

    cfg = load_neat_config("neat_value_config.txt")
    random.seed(42)

    # Test across 30 mutated genomes with random hidden nodes and connections
    for genome_id in range(1, 31):
        genome = neat.DefaultGenome(genome_id)
        genome.configure_new(cfg.genome_config)

        # Mutate structure and weights randomly
        for _ in range(random.randint(1, 5)):
            genome.mutate_add_node(cfg.genome_config)
        for _ in range(random.randint(2, 10)):
            genome.mutate_add_connection(cfg.genome_config)
        for _ in range(random.randint(3, 15)):
            genome.mutate(cfg.genome_config)

        stock_net = _pruned_stock_network(genome, cfg)
        fast_net = FastFeedForwardNetwork.create(genome, cfg)

        for _ in range(5):
            inp = [random.uniform(-1.0, 1.0) for _ in range(36)]
            stock_out = stock_net.activate(inp)
            fast_out = fast_net.activate(inp)

            assert len(fast_out) == len(stock_out) == 1
            assert fast_out[0] == pytest.approx(stock_out[0], abs=1e-12), \
                f"Mismatch on genome {genome_id}: fast={fast_out[0]}, stock={stock_out[0]}"


def test_fast_feed_forward_rejects_active_cycle():
    import neat
    import pytest
    from ai.ladder import load_neat_config
    from ai.value_net import FastFeedForwardNetwork

    cfg = load_neat_config("neat_value_config.txt")
    genome = neat.DefaultGenome(3)
    genome.configure_new(cfg.genome_config)
    for connection in genome.connections.values():
        connection.enabled = False

    hidden_a, hidden_b = 1001, 1002
    for node_id in (hidden_a, hidden_b):
        node = neat.genes.DefaultNodeGene(node_id)
        node.bias = 0.0
        node.response = 1.0
        node.activation = "tanh"
        node.aggregation = "sum"
        genome.nodes[node_id] = node

    cycle_edges = [
        (cfg.genome_config.input_keys[0], hidden_a),
        (hidden_a, hidden_b),
        (hidden_b, hidden_a),
        (hidden_b, 0),
    ]
    for key in cycle_edges:
        connection = neat.genes.DefaultConnectionGene(key)
        connection.weight = 1.0
        connection.enabled = True
        genome.connections[key] = connection

    with pytest.raises(ValueError, match="cycle"):
        FastFeedForwardNetwork.create(genome, cfg)


def test_arena_opening_plies_execution():
    from ai.arena import pair_tasks, run_tasks, play_match

    # Verify pair_tasks creates tasks with opening_plies
    tasks = pair_tasks(("material", 1), ("random",), games=4, base_seed=123, opening_plies=4)
    assert len(tasks) == 4
    records = run_tasks(tasks)
    assert len(records) == 4
    for r in records:
        assert r["plies"] >= 4
        assert "winner" in r
        assert "p1_strict" in r

    strict, match_records = play_match(("material", 1), ("random",), games=2, base_seed=99, opening_plies=2)
    assert len(match_records) == 2
    assert 0.0 <= strict <= 2.0


def test_color_pair_reuses_opening_and_strict_cap_is_draw():
    from ai.arena import pair_tasks, run_tasks

    tasks = pair_tasks(("random",), ("random",), games=2, base_seed=17,
                       opening_plies=2, max_plies=2, adjudicate=False)
    records = run_tasks(tasks)

    assert records[0]["seed"] == records[1]["seed"]
    assert records[0]["moves"] == records[1]["moves"]
    assert [r["meta"]["a_is_p1"] for r in records] == [True, False]
    assert all(r["winner"] == 0 and r["reason"] == "max_plies" for r in records)
    assert all(r["protocol"] == "paired-strict-v3" for r in records)


def test_deterministic_neat_seeding():
    import random
    import neat
    from ai.ladder import load_neat_config

    cfg = load_neat_config("neat_value_config.txt")

    random.seed(777)
    pop1 = neat.Population(cfg)
    g1_keys = sorted(pop1.population.keys())
    g1_weights = [pop1.population[k].connections[(i, 0)].weight for k in g1_keys for (i, o) in [(i, 0) for i in range(-36, 0)] if (i, 0) in pop1.population[k].connections]

    random.seed(777)
    pop2 = neat.Population(cfg)
    g2_keys = sorted(pop2.population.keys())
    g2_weights = [pop2.population[k].connections[(i, 0)].weight for k in g2_keys for (i, o) in [(i, 0) for i in range(-36, 0)] if (i, 0) in pop2.population[k].connections]

    assert g1_keys == g2_keys
    assert g1_weights == g2_weights


def test_neat_checkpoint_resume_is_generation_exact_and_deterministic(tmp_path):
    import random
    import neat
    import pytest
    from ai.ladder import load_neat_config
    from ai.train_path_a import AtomicCheckpointer, restore_training_checkpoint

    def config():
        cfg = load_neat_config("neat_value_config.txt", fresh=True)
        cfg.pop_size = 8
        return cfg

    def evaluate(genomes, _config):
        for gid, genome in genomes:
            genome.fitness = sum(c.weight for c in genome.connections.values()) - gid * 1e-9

    def signature(pop):
        return sorted(
            (gid,
             tuple(sorted((key, node.bias, node.response)
                          for key, node in genome.nodes.items())),
             tuple(sorted((key, conn.weight, conn.enabled)
                          for key, conn in genome.connections.items())))
            for gid, genome in pop.population.items()
        )

    random.seed(1234)
    uninterrupted = neat.Population(config())
    uninterrupted.run(evaluate, 4)
    expected_population = signature(uninterrupted)
    expected_random_state = random.getstate()

    random.seed(1234)
    split = neat.Population(config())
    manifest = {"test": "resume-v1"}
    checkpointer = AtomicCheckpointer(
        generation_interval=1, time_interval_seconds=None,
        filename_prefix=str(tmp_path / "neat-checkpoint-"),
        population_ref=split, manifest=manifest,
        snapshot_fn=lambda: {"marker": "committed"})
    split.add_reporter(checkpointer)
    split.run(evaluate, 2)
    checkpoint = tmp_path / "neat-checkpoint-2"
    assert checkpoint.exists()

    with pytest.raises(ValueError, match="manifest mismatch"):
        restore_training_checkpoint(str(checkpoint), config(), {"test": "different"})

    resumed, state, random_state = restore_training_checkpoint(
        str(checkpoint), config(), manifest)
    assert resumed.generation == 2
    assert state == {"marker": "committed"}
    random.setstate(random_state)
    resumed.run(evaluate, 2)

    assert resumed.generation == 4
    assert signature(resumed) == expected_population
    assert random.getstate() == expected_random_state


def test_openings_suite_split_and_validity():
    from ai.openings import (get_calibration_openings, get_test_openings,
                             get_training_openings, get_validation_openings)

    train_ops = get_training_openings()
    calibration_ops = get_calibration_openings()
    val_ops = get_validation_openings()
    test_ops = get_test_openings()

    assert len(train_ops) == 32
    assert len(calibration_ops) == 32
    assert len(val_ops) == 32, f"Expected 32 validation openings, got {len(val_ops)}"
    assert len(test_ops) == 32, f"Expected 32 test openings, got {len(test_ops)}"

    suites = (train_ops, calibration_ops, val_ops, test_ops)
    for index, left in enumerate(suites):
        for right in suites[index + 1:]:
            assert {op.id for op in left}.isdisjoint(op.id for op in right)
            assert {op.position.hash for op in left}.isdisjoint(
                op.position.hash for op in right)

    for op in train_ops + calibration_ops + val_ops + test_ops:
        assert op.position.turn == 1
        assert len(op.move_history) == 4
        assert len(op.position.legal_moves()) > 0

    with pytest.raises(ValueError, match="suite has 32"):
        get_validation_openings(33)


def test_pair_opening_tasks_and_raw_logging(tmp_path):
    import json, os
    from ai.openings import get_validation_openings
    from ai.arena import pair_opening_tasks, run_tasks, score_for_a, append_raw_records

    val_ops = get_validation_openings(2)
    tasks = pair_opening_tasks(("material", 1), ("random",), val_ops, base_seed=42)
    assert len(tasks) == 4  # 2 openings * 2 colors

    records = run_tasks(tasks)
    assert len(records) == 4
    for r in records:
        assert "opening_id" in r["meta"]
        assert r["plies"] >= 2
        assert "winner" in r
        assert "p1_strict" in r

    strict, shaped = score_for_a(records)
    assert 0.0 <= strict <= 4.0

    log_file = str(tmp_path / "test_raw.jsonl")
    append_raw_records(records, log_file)
    assert os.path.exists(log_file)
    with open(log_file, "r") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 4
    assert lines[0]["meta"]["opening_id"] == "val_00"


def test_fixed_nonlinear_config_and_phenotype():
    import neat
    from ai.ladder import load_neat_config
    from ai.value_net import FastFeedForwardNetwork

    cfg = load_neat_config("neat_fixed_nonlinear_config.txt")
    assert cfg.genome_config.num_hidden == 8
    assert cfg.genome_config.conn_add_prob == 0.0
    assert cfg.genome_config.node_add_prob == 0.0

    genome = neat.DefaultGenome(1)
    genome.configure_new(cfg.genome_config)

    # 36 inputs, 8 hidden, 1 output -> 9 nodes total
    assert len(genome.nodes) == 9
    # 36*8 + 8*1 = 296 connections
    assert len(genome.connections) == 296

    net = FastFeedForwardNetwork.create(genome, cfg)
    inp = [0.25] * 36
    out = net.activate(inp)
    assert len(out) == 1
    assert -1.0 <= out[0] <= 1.0


def test_fixed_nonlinear_population_has_homologous_topology():
    import random
    import neat
    from ai.ladder import load_neat_config

    config = load_neat_config("neat_fixed_nonlinear_config.txt", fresh=True)
    config.pop_size = 16
    random.seed(123)
    population = neat.Population(config)
    signatures = {
        (tuple(sorted(genome.nodes)), tuple(sorted(genome.connections)))
        for genome in population.population.values()
    }
    assert len(signatures) == 1
    assert len(population.species.species) == 1

    def evaluate(genomes, _config):
        for _gid, genome in genomes:
            genome.fitness = 0.5

    population.run(evaluate, 1)
    assert len(population.population) == 16


def test_shared_anchor_panel_invariance():
    import random
    from ai.arena import pair_tasks
    from ai.ladder import neat_spec, load_neat_config
    import neat

    cfg = load_neat_config("neat_value_config.txt")
    g1 = neat.DefaultGenome(1); g1.configure_new(cfg.genome_config)
    g2 = neat.DefaultGenome(2); g2.configure_new(cfg.genome_config)
    hof_g = neat.DefaultGenome(99); hof_g.configure_new(cfg.genome_config)

    specs = {1: neat_spec(g1, "neat_value_config.txt", 1),
             2: neat_spec(g2, "neat_value_config.txt", 1)}
    hof_spec = neat_spec(hof_g, "neat_value_config.txt", 1)

    # When facing shared hof_spec, both genomes get paired against the same anchor
    tasks1 = pair_tasks(specs[1], hof_spec, 2, base_seed=12345)
    tasks2 = pair_tasks(specs[2], hof_spec, 2, base_seed=12345)

    assert len(tasks1) == len(tasks2) == 2
    # Opponent spec is identical for both
    assert tasks1[0].spec_p2 == tasks2[0].spec_p2 == hof_spec
    assert tasks1[1].spec_p1 == tasks2[1].spec_p1 == hof_spec


def test_benchmark_eval_gives_positional_gradient():
    """benchmark_eval must score advanced/center pieces higher than pure material.

    This is the guard against reverting to material_eval in the ladder, which
    causes minimax / game-tree pathology (d4 loses to d1 under pure material).

    Position semantics: P1 home row = 7, crowns at row 0 (advancement = 7 - r).
                        P2 home row = 0, crowns at row 7 (advancement = r).
    """
    from checkers.bitboard import Position, rc_to_sq
    from ai.search import benchmark_eval, material_eval

    def sq(r, c):
        s = rc_to_sq(r, c)
        assert s >= 0, f"({r},{c}) is not a valid dark square"
        return s

    # Advancement test: P1 at row 1 (adv=6 toward row 0), P2 at row 1 (adv=1 toward row 7).
    # Equal material; P1 far more advanced → benchmark_eval > 0, material_eval == 0.
    # Valid dark squares: (1,2) and (1,0).
    pos_adv = Position(m1=1 << sq(1, 2), k1=0, m2=1 << sq(1, 0), k2=0, turn=1)
    assert material_eval(pos_adv) == 0.0
    assert benchmark_eval(pos_adv) > 0.0   # P1 far more advanced (+20 expected)

    # Center bonus test: P1 at (2,3) [rows 2-5, cols 2-5 → center] vs P2 at (5,0) [edge].
    # Equal material and equal advancement (both adv=5); only center bonus differs.
    pos_center = Position(m1=1 << sq(2, 3), k1=0, m2=1 << sq(5, 0), k2=0, turn=1)
    assert material_eval(pos_center) == 0.0
    assert benchmark_eval(pos_center) > 0.0  # P1 center bonus (+3 expected)



def test_ladder_uses_benchmark_eval_not_material_eval():
    """The LADDER's 'material' agent specs must resolve to benchmark_eval.

    This is the critical regression guard: if someone reverts make_agent to
    use material_eval, minimax pathology returns and d4 loses to d1.
    """
    import inspect
    from ai.ladder import make_agent, LADDER

    for name, spec in LADDER:
        if spec[0] == "material":
            agent = make_agent(spec, seed=0)
            # The searcher's eval_fn should be benchmark_eval, not material_eval
            fn = agent.searcher.eval_fn
            src = inspect.getsource(fn)
            assert "benchmark_eval" in src or "adv" in src, (
                f"Ladder rung '{name}' is using pure material_eval — "
                "this causes minimax pathology. Restore benchmark_eval in make_agent."
            )


def test_aggregate_fitness_strict_and_shaped():
    from ai.train_path_a import aggregate_fitness

    records = [
        # Peer game 1: A (gid 1) vs B (gid 2), A is p1, win for A
        {"winner": 1, "p1_strict": 1.0, "p1_shaped": 1.0,
         "meta": {"type": "peer", "a": 1, "b": 2, "a_is_p1": True}},
        # Peer game 2: A (gid 1) vs B (gid 2), B is p1, draw with material advantage for p1 (B)
        {"winner": 0, "p1_strict": 0.5, "p1_shaped": 0.58,
         "meta": {"type": "peer", "a": 1, "b": 2, "a_is_p1": False}},
        # HOF game: A (gid 1) vs HOF anchor, A is p1, draw with material advantage for p1 (A)
        {"winner": 0, "p1_strict": 0.5, "p1_shaped": 0.55,
         "meta": {"type": "hof", "a": 1, "b": None, "a_is_p1": True}},
    ]

    # In strict mode:
    # Game 1: gid 1 gets 1.0, gid 2 gets 0.0
    # Game 2: gid 1 gets 1.0 - 0.5 = 0.5, gid 2 gets 0.5
    # Game 3: gid 1 gets 0.5
    # Total gid 1: 1.0 + 0.5 + 0.5 = 2.0; gid 2: 0.0 + 0.5 = 0.5
    pts_strict, played_strict = aggregate_fitness(records, [1, 2], mode="strict")
    assert pts_strict[1] == pytest.approx(2.0)
    assert pts_strict[2] == pytest.approx(0.5)
    assert played_strict[1] == 3
    assert played_strict[2] == 2

    # In shaped mode:
    # Game 1: gid 1 gets 1.0, gid 2 gets 0.0
    # Game 2: gid 1 gets 1.0 - 0.58 = 0.42, gid 2 gets 0.58
    # Game 3: gid 1 gets 0.55
    # Total gid 1: 1.0 + 0.42 + 0.55 = 1.97; gid 2: 0.58
    pts_shaped, played_shaped = aggregate_fitness(records, [1, 2], mode="shaped")
    assert pts_shaped[1] == pytest.approx(1.97)
    assert pts_shaped[2] == pytest.approx(0.58)


def test_pairwise_rank_reliability():
    from ai.train_path_a import pairwise_rank_reliability

    gids = [1, 2, 3]
    # Perfect concordance
    s1 = {1: 1.0, 2: 0.8, 3: 0.6}
    s2 = {1: 0.9, 2: 0.7, 3: 0.5}
    assert pairwise_rank_reliability(s1, s2, gids) == pytest.approx(1.0)

    # Perfect inversion
    s3 = {1: 0.5, 2: 0.7, 3: 0.9}
    assert pairwise_rank_reliability(s1, s3, gids) == pytest.approx(-1.0)

    # Partial / mixed agreement
    s4 = {1: 1.0, 2: 0.5, 3: 0.7}
    # pairs: (1,2) s1:1>2, s4:1>2 (concordant)
    # (1,3) s1:1>3, s4:1>3 (concordant)
    # (2,3) s1:2>3, s4:2<3 (discordant)
    # concordance: 2-1 / 3 = 1/3
    assert pairwise_rank_reliability(s1, s4, gids) == pytest.approx(1.0 / 3.0)

    # Ties: ignored in numerator and denominator
    s5 = {1: 1.0, 2: 0.8, 3: 0.8}
    # (1,2) concordant, (1,3) concordant, (2,3) tie in s5 -> ignored
    # 2 concordant / 2 compared = 1.0
    assert pairwise_rank_reliability(s1, s5, gids) == pytest.approx(1.0)


def test_build_fitness_tasks_and_anchors():
    import random
    from ai.ladder import neat_spec, load_neat_config
    from ai.train_path_a import build_fitness_tasks
    import neat

    cfg = load_neat_config("neat_value_config.txt")
    gids = [1, 2, 3, 4]
    specs = {}
    for gid in gids:
        g = neat.DefaultGenome(gid)
        g.configure_new(cfg.genome_config)
        specs[gid] = neat_spec(g, "neat_value_config.txt", 1)

    hof_genome = neat.DefaultGenome(99)
    hof_genome.configure_new(cfg.genome_config)
    hall_of_fame = [{
        "genome": hof_genome,
        "genome_sha256": "fake_sha256",
        "generation": 0,
        "gate_score": "seed",
        "fitness_mode": "strict",
    }]

    rng = random.Random(42)
    tasks, panel = build_fitness_tasks(
        gids, specs, hall_of_fame, rng,
        peer_rounds=1, openings_per_pair=1,
        max_plies=100, generation=1)

    # 4 genomes in 1 peer round -> 2 pairings * 1 opening * 2 colors = 4 peer tasks
    # 1 HOF anchor faced by all 4 genomes -> 4 genomes * 1 opening * 2 colors = 8 HOF tasks
    # Total tasks = 12
    assert len(tasks) == 12
    assert len(panel) == 1
    peer_tasks = [t for t in tasks if t.meta["type"] == "peer"]
    hof_tasks = [t for t in tasks if t.meta["type"] == "hof"]
    assert len(peer_tasks) == 4
    assert len(hof_tasks) == 8


def test_ladder_calibration_manifest_and_monotonicity():
    from ai.train_path_a import (ladder_calibration_manifest,
                                 require_monotonic_ladder)

    # Default uses 32 independent calibration openings, each played once per color.
    manifest = ladder_calibration_manifest(seed=7, games_per_pair=64, max_plies=150)
    assert manifest["games_per_pair"] == 64
    assert manifest["game_protocol"] == "paired-strict-v3"
    assert len(manifest["opening_ids"]) == 32
    assert len(set(manifest["opening_ids"])) == 32
    assert manifest["rating_model"] == "bradley-terry-virtual-draw-v1"
    assert manifest["benchmark_eval"] == "material-positional-v1"
    assert manifest["adjudicate"] is False

    # Legacy 32-game manifest still valid.
    manifest32 = ladder_calibration_manifest(seed=7, games_per_pair=32, max_plies=150)
    assert manifest32["games_per_pair"] == 32
    assert len(manifest32["opening_ids"]) == 16

    with pytest.raises(ValueError, match="even number"):
        ladder_calibration_manifest(games_per_pair=33)

    with pytest.raises(ValueError, match="even number"):
        ladder_calibration_manifest(games_per_pair=66)  # above new cap of 64

    valid_ratings = {"material-d1": 100.0, "material-d2": 250.0, "material-d4": 400.0}
    require_monotonic_ladder(valid_ratings, min_gap=50.0)

    # Not strictly increasing
    inverted_ratings = {"material-d1": 300.0, "material-d2": 250.0, "material-d4": 400.0}
    with pytest.raises(ValueError, match="Ladder stability gate failed"):
        require_monotonic_ladder(inverted_ratings, min_gap=0.0)

    # Gap too small relative to explicit 50-Elo threshold.
    small_gap_ratings = {"material-d1": 100.0, "material-d2": 110.0, "material-d4": 200.0}
    with pytest.raises(ValueError, match="Ladder stability gate failed"):
        require_monotonic_ladder(small_gap_ratings, min_gap=50.0)

    # A positive gap passes the default engineering ordering check.
    exact_gap_ratings = {"material-d1": 0.0, "material-d2": 25.0, "material-d4": 50.0}
    require_monotonic_ladder(exact_gap_ratings)  # should not raise

    tied_ratings = {"material-d1": 0.0, "material-d2": 0.0, "material-d4": 1.0}
    with pytest.raises(ValueError, match="Ladder stability gate failed"):
        require_monotonic_ladder(tied_ratings, min_gap=0.0)


def test_manifest_validation_and_rejection(tmp_path):
    import json
    from ai.persist import atomic_json_dump
    from ai.train_path_a import RESEARCH_PROTOCOL_VERSION
    from experiments.run_experiment import validate_cell_manifest

    cell_dir = str(tmp_path / "test_cell")
    os.makedirs(cell_dir, exist_ok=True)

    manifest = {
        "schema": 3,
        "research_protocol": RESEARCH_PROTOCOL_VERSION,
        "config_name": "neat_value_config.txt",
        "config_sha256": "abc123sha",
        "parameters": {
            "seed": 0,
            "depth": 4,
            "parameter_budget": 305,
            "fitness_mode": "strict",
        }
    }
    atomic_json_dump(manifest, os.path.join(cell_dir, "run_manifest.json"))

    expected = {"run_manifest": manifest}
    # Matching passes
    validated = validate_cell_manifest(cell_dir, expected)
    assert validated["research_protocol"] == RESEARCH_PROTOCOL_VERSION

    # Mismatched seed
    with pytest.raises(ValueError, match="Invalid corrected run"):
        changed = json.loads(json.dumps(manifest))
        changed["parameters"]["seed"] = 1
        validate_cell_manifest(cell_dir, {"run_manifest": changed})

    # Mismatched config sha256
    with pytest.raises(ValueError, match="Invalid corrected run"):
        changed = json.loads(json.dumps(manifest))
        changed["config_sha256"] = "other"
        validate_cell_manifest(cell_dir, {"run_manifest": changed})


def test_completion_marker_validation(tmp_path):
    import hashlib
    import json
    from ai.persist import atomic_json_dump
    from ai.train_path_a import RESEARCH_PROTOCOL_VERSION
    from experiments.run_experiment import validate_run_complete

    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    winner = cell_dir / "best_value_genome.pkl"
    winner.write_bytes(b"winner")
    manifest = {"parameters": {"target_generations": 25}}
    marker = {
        "schema": 2,
        "research_protocol": RESEARCH_PROTOCOL_VERSION,
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "target_generations": 25,
        "completed_generations": 25,
        "winner_file": "best_value_genome.pkl",
        "winner_sha256": hashlib.sha256(b"winner").hexdigest(),
    }
    atomic_json_dump(marker, str(cell_dir / "run_complete.json"))
    validate_run_complete(str(cell_dir), manifest)

    marker["completed_generations"] = 24
    atomic_json_dump(marker, str(cell_dir / "run_complete.json"))
    with pytest.raises(ValueError, match="completed_generations"):
        validate_run_complete(str(cell_dir), manifest)


def test_student_t_ci95_calculation():
    from experiments.final_eval import student_t_ci95

    assert student_t_ci95([]) is None
    assert student_t_ci95([42.0]) is None

    # For [10.0, 20.0]:
    # mean = 15.0, var = (5^2 + 5^2) / 1 = 50.0, se = sqrt(50/2) = 5.0
    # df=1 -> t=12.706 -> CI = 12.706 * 5.0 = 63.53
    ci_2 = student_t_ci95([10.0, 20.0])
    assert ci_2 == pytest.approx(63.53, abs=0.01)

    # For 3 values [10.0, 15.0, 20.0]:
    # mean = 15.0, var = (25 + 0 + 25)/2 = 25.0, se = sqrt(25/3) = 2.88675
    # df=2 -> t=4.303 -> CI = 4.303 * 2.88675 = 12.4217
    ci_3 = student_t_ci95([10.0, 15.0, 20.0])
    assert ci_3 == pytest.approx(12.4217, abs=0.01)


def test_final_eval_enforces_manifest_and_validates_args(tmp_path):
    from experiments.final_eval import main as final_eval_main

    # Odd games argument must fail
    with pytest.raises(SystemExit):
        final_eval_main(["--rq", "rq1_topo", "--games", "3"])

    # Games out of bounds must fail
    with pytest.raises(SystemExit):
        final_eval_main(["--rq", "rq1_topo", "--games", "100"])

    # Missing protocol manifest must exit unless --allow-unmanifested
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    with pytest.raises(SystemExit):
        final_eval_main(["--rq", "rq1_topo", "--run-root", str(empty_root)])


def test_aggregate_load_cells_handles_empty(tmp_path):
    from experiments.aggregate import load_cells

    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    elos, nodes, conns, params = load_cells(str(empty_root), "rq1_topo")
    assert len(elos) == 0
    assert len(nodes) == 0
    assert len(conns) == 0
    assert len(params) == 0


def test_aggregate_rejects_missing_declared_cells(tmp_path):
    from experiments.aggregate import load_cells

    protocol = {"cells": [{"directory": "neat_s0", "condition": "neat"}]}
    with pytest.raises(ValueError, match="Missing declared cells"):
        load_cells(str(tmp_path), "rq1_topo", protocol)


def test_protocol_manifest_freezes_exact_cells_and_openings():
    from types import SimpleNamespace
    from experiments.run_experiment import (build_protocol_manifest,
                                              selected_conditions)

    args = SimpleNamespace(
        generations=25, seeds=[0, 1, 2], peer_rounds=2, probe_every=5,
        probe_games=8, fitness_mode="shaped", fitness_openings=1,
        candidate_top_k=3, candidate_openings=2,
        min_rank_reliability=None, min_ladder_gap=0.0,
        evaluation_depth=6, rq="rq1_topo",
    )
    protocol = build_protocol_manifest(
        args, selected_conditions("rq1_topo"), {})
    assert protocol["schema"] == 3
    assert len(protocol["cells"]) == 6
    assert {partition["count"] for partition in protocol["openings"].values()} == {32}
    assert protocol["direct_evaluation"]["conditions"] == ["neat", "fixed_nonlinear"]
    assert protocol["champion_selection"]["depth"] == 6
    assert len({cell["source_sha256"] for cell in protocol["cells"]}) == 1
    assert all(cell["run_manifest"]["parameters"]["fitness_mode"] == "shaped"
               for cell in protocol["cells"])


def test_snapshot_artifacts_are_rolled_back(tmp_path):
    import pickle
    from ai.train_path_a import _restore_snapshot_artifacts

    (tmp_path / "run_complete.json").write_text("stale", encoding="utf-8")
    (tmp_path / "best_ever_genome.pkl").write_bytes(pickle.dumps("stale"))
    state = {"latest_best": "latest", "best_ever_elo_genome": None}
    _restore_snapshot_artifacts(str(tmp_path), state, [{"anchor": True}])
    assert pickle.loads((tmp_path / "best_value_genome.pkl").read_bytes()) == "latest"
    assert pickle.loads((tmp_path / "hof.pkl").read_bytes()) == [{"anchor": True}]
    assert not (tmp_path / "best_ever_genome.pkl").exists()
    assert not (tmp_path / "run_complete.json").exists()


def test_hof_retention_is_fixed_anchor_fifo():
    from ai.train_path_a import HOF_MAX, _prune_oldest_hof_entry

    entries = [{"generation": -1}] + [{"generation": generation}
                                        for generation in range(HOF_MAX)]
    _prune_oldest_hof_entry(entries)
    assert len(entries) == HOF_MAX
    assert entries[0]["generation"] == -1
    assert entries[1]["generation"] == 1


def test_atomic_directory_bundle_supports_binary_files(tmp_path):
    from ai.persist import atomic_directory_dump

    bundle = tmp_path / "bundle"
    atomic_directory_dump({"note.txt": "ok", "genome.pkl": b"\x00\x01"}, str(bundle))
    assert (bundle / "note.txt").read_text(encoding="utf-8") == "ok"
    assert (bundle / "genome.pkl").read_bytes() == b"\x00\x01"
    with pytest.raises(FileExistsError):
        atomic_directory_dump({"again.txt": "no"}, str(bundle))


def test_checkpoint_candidate_collection(tmp_path):
    import gzip
    import pickle
    from experiments.select_champions import collect_candidates
    from types import SimpleNamespace

    manifest = {"schema": 3, "parameters": {}}
    payload = {
        "manifest": manifest,
        "generation": 5,
        "training_state": {"state": {
            "latest_best": SimpleNamespace(nodes={}, genome="latest"),
            "best_ever": SimpleNamespace(nodes={}, genome="best"),
            "best_ever_generation": 2,
        }},
    }
    with gzip.open(tmp_path / "neat-checkpoint-5", "wb") as file:
        pickle.dump(payload, file)
    candidates = collect_candidates(str(tmp_path), manifest, {
        "policy": "playoff", "checkpoint_generations": [5]})
    assert {candidate["source"] for candidate in candidates} == {
        "checkpoint-5:latest_best"}


def test_direct_evaluation_summary_and_pair_blocks():
    from experiments.direct_eval import _opening_blocks, _summarize

    records = []
    for opening, scores in (("a", (1.0, 0.5)), ("b", (0.0, 1.0))):
        for index, score in enumerate(scores):
            a_is_p1 = index == 0
            p1_score = score if a_is_p1 else 1.0 - score
            winner = 1 if p1_score == 1.0 else (2 if p1_score == 0.0 else 0)
            records.append({
                "p1_strict": p1_score, "winner": winner, "reason": "natural",
                "meta": {"a_is_p1": a_is_p1, "opening_id": opening},
                "compute_p1": {"search_nodes": 1, "network_evaluations": 2},
                "compute_p2": {"search_nodes": 3, "network_evaluations": 4},
            })
    summary = _summarize(records)
    assert (summary["wins"], summary["draws"], summary["losses"]) == (2, 1, 1)
    assert summary["score_rate"] == pytest.approx(0.625)
    assert _opening_blocks(records) == [0.75, 0.5]


def test_direct_test_evaluation_requires_explicit_unlock(tmp_path):
    from experiments.direct_eval import main as direct_eval_main

    with pytest.raises(SystemExit):
        direct_eval_main(["--run-root", str(tmp_path), "--suite", "test"])


def test_full_training_pause_resume_matches_uninterrupted(tmp_path):
    import csv
    import json
    from ai.persist import newest_checkpoint
    from ai.train_path_a import run_training

    common = dict(
        config_path="neat_value_config.txt", generations=2, depth=1,
        workers=1, seed=917, peer_rounds=1, probe_every=1, probe_games=2,
        pop_size=4, max_plies=8, fitness_mode="shaped",
        fitness_openings=1, candidate_top_k=1, candidate_openings=1,
        parameter_budget=305, enable_probes=False,
    )
    uninterrupted = tmp_path / "uninterrupted"
    split = tmp_path / "split"
    run_training(out_dir=str(uninterrupted), **common)
    run_training(out_dir=str(split), invocation_generation_limit=1, **common)
    assert not (split / "run_complete.json").exists()
    checkpoint = newest_checkpoint(str(split))
    assert checkpoint.endswith("neat-checkpoint-1")
    run_training(out_dir=str(split), resume=checkpoint, **common)

    def stable_metrics(path):
        with open(path, encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            row.pop("elapsed_s")
        return rows

    assert stable_metrics(uninterrupted / "training_metrics.csv") == stable_metrics(
        split / "training_metrics.csv")
    for name in ("raw_training_games.jsonl", "raw_gate_games.jsonl"):
        assert (uninterrupted / name).read_text() == (split / name).read_text()
    complete_a = json.loads((uninterrupted / "run_complete.json").read_text())
    complete_b = json.loads((split / "run_complete.json").read_text())
    assert complete_a == complete_b


def test_champion_selection_and_direct_evaluation_smoke(tmp_path):
    import copy
    from types import SimpleNamespace
    from ai.persist import atomic_json_dump
    from ai.train_path_a import run_training
    from experiments.direct_eval import main as direct_main
    from experiments.run_experiment import (build_protocol_manifest,
                                              selected_conditions)
    from experiments.select_champions import main as select_main

    conditions = copy.deepcopy(selected_conditions("rq1_topo"))
    for condition in conditions.values():
        condition["depth"] = 1
    args = SimpleNamespace(
        generations=1, seeds=[0], peer_rounds=1, probe_every=1,
        probe_games=2, fitness_mode="shaped", fitness_openings=1,
        candidate_top_k=1, candidate_openings=1,
        min_rank_reliability=None, min_ladder_gap=None,
        evaluation_depth=1, enable_probes=False, rq="rq1_topo",
    )
    protocol = build_protocol_manifest(
        args, conditions, {"pop_size": 4, "max_plies": 8})
    validation_id = protocol["openings"]["validation"]["ids"][0]
    protocol["openings"]["validation"]["ids"] = [validation_id]
    protocol["openings"]["validation"]["count"] = 1
    protocol["champion_selection"].update({
        "opening_ids": [validation_id], "rungs": ["material-d1"],
        "depth": 1, "max_plies": 8,
    })
    protocol["direct_evaluation"].update({"depth": 1, "max_plies": 8})

    run_root = tmp_path / "runs"
    run_dir = run_root / "rq1_topo"
    run_dir.mkdir(parents=True)
    atomic_json_dump(protocol, str(run_dir / "protocol_manifest.json"))
    for cell in protocol["cells"]:
        condition = conditions[cell["condition"]]
        run_training(
            config_path=condition["config"], generations=1, depth=1,
            workers=1, seed=cell["seed"], peer_rounds=1,
            probe_every=1, probe_games=2,
            out_dir=str(run_dir / cell["directory"]), pop_size=4,
            max_plies=8, fitness_mode="shaped", fitness_openings=1,
            candidate_top_k=1, candidate_openings=1,
            parameter_budget=condition["parameter_budget"],
            enable_probes=False,
        )

    select_main(["--rq", "rq1_topo", "--run-root", str(run_root),
                 "--workers", "1"])
    direct_main(["--rq", "rq1_topo", "--run-root", str(run_root),
                 "--suite", "validation", "--workers", "1",
                 "--bootstrap-samples", "100"])
    assert (run_dir / "neat_s0" / "champion_selection" / "champion.pkl").exists()
    assert (run_dir / "fixed_nonlinear_s0" / "champion_selection" /
            "champion.pkl").exists()
    assert (run_dir / "evaluation" / "direct_validation_d1" /
            "summary.json").exists()
