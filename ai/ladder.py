"""Playing agents and the fixed reference-opponent ladder.

Agents are constructed from picklable *specs* so they can be shipped to
worker processes:

- ``('random',)``                                   uniform random legal move
- ``('material', depth)``                           alpha-beta, benchmark eval
- ``('neat', genome_bytes, config_path, depth)``    alpha-beta, evolved value net

The ladder (Random, Material-1/2/4/6) is used for MEASUREMENT ONLY - never
for fitness - so the evolved players cannot overfit their benchmark.
"""

from __future__ import annotations

import copy
import pickle
import random
import sys

import neat

from ai.search import Searcher, benchmark_eval
from ai.value_net import ValueNetwork

_CONFIG_CACHE: dict[str, neat.Config] = {}
BENCHMARK_EVAL_VERSION = "material-positional-v1"


class DefaultGenome(neat.DefaultGenome):
    """Give configured initial hidden nodes common innovation IDs.

    neat-python otherwise allocates fresh hidden IDs for every initial genome,
    making identical fixed topologies entirely disjoint during speciation and
    crossover.
    """

    def configure_new(self, config):
        super().configure_new(config)
        hidden = sorted(key for key in self.nodes
                        if key not in config.output_keys)
        canonical = range(max(config.output_keys, default=-1) + 1,
                          max(config.output_keys, default=-1) + 1 + len(hidden))
        mapping = dict(zip(hidden, canonical))
        if all(old == new for old, new in mapping.items()):
            return
        remapped_nodes = {}
        for old_key, gene in self.nodes.items():
            new_key = mapping.get(old_key, old_key)
            gene.key = new_key
            remapped_nodes[new_key] = gene
        remapped_connections = {}
        for (source, target), gene in self.connections.items():
            new_key = (mapping.get(source, source), mapping.get(target, target))
            gene.key = new_key
            remapped_connections[new_key] = gene
        self.nodes = remapped_nodes
        self.connections = remapped_connections


def load_neat_config(path: str, fresh: bool = False) -> neat.Config:
    if fresh:
        return neat.Config(DefaultGenome, neat.DefaultReproduction,
                           neat.DefaultSpeciesSet, neat.DefaultStagnation, path)
    cfg = _CONFIG_CACHE.get(path)
    if cfg is None:
        cfg = neat.Config(DefaultGenome, neat.DefaultReproduction,
                          neat.DefaultSpeciesSet, neat.DefaultStagnation, path)
        _CONFIG_CACHE[path] = cfg
    return cfg


class RandomAgent:
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def select(self, game):
        moves = game.engine_moves()
        return self.rng.choice(moves) if moves else None


class SearchAgent:
    def __init__(self, eval_fn, depth, seed=None, name="search"):
        self.searcher = Searcher(eval_fn, depth=depth, seed=seed)
        self.depth = depth
        self.name = name

    def select(self, game, max_seconds=None):
        return self.searcher.best_move(game, max_seconds=max_seconds)


def make_agent(spec: tuple, seed=None):
    kind = spec[0]
    if kind == "random":
        return RandomAgent(seed)
    if kind == "material":
        depth = spec[1]
        return SearchAgent(benchmark_eval, depth, seed, name=f"material-d{depth}")
    if kind == "neat":
        _, genome_bytes, config_path, depth = spec
        genome = pickle.loads(genome_bytes)
        config = load_neat_config(config_path)
        net = ValueNetwork(genome, config)
        return SearchAgent(net.evaluate, depth, seed, name=f"neat-d{depth}")
    raise ValueError(f"Unknown agent spec: {spec!r}")


def genome_bytes(genome) -> bytes:
    """Normalize node labels so checkpoint string aliasing cannot change identity."""
    normalized = copy.copy(genome)
    normalized.nodes = {}
    for key, node in genome.nodes.items():
        node = copy.copy(node)
        node.activation = sys.intern(node.activation)
        node.aggregation = sys.intern(node.aggregation)
        normalized.nodes[key] = node
    return pickle.dumps(normalized, protocol=pickle.HIGHEST_PROTOCOL)


def neat_spec(genome, config_path: str, depth: int) -> tuple:
    return ("neat", genome_bytes(genome), config_path, depth)


# Measurement ladder: name -> spec. Material-d1 is the classic greedy player.
LADDER = [
    ("random", ("random",)),
    ("material-d1", ("material", 1)),
    ("material-d2", ("material", 2)),
    ("material-d4", ("material", 4)),
    ("material-d6", ("material", 6)),
]
