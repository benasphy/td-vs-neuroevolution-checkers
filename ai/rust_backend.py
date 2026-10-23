"""Bridge from the Python agent specs / match tasks to the Rust engine.

``play_task_rust`` is a drop-in replacement for ``ai.arena.play_task``: it
accepts the same ``MatchTask`` and returns a record with the same fields
(plus ``engine``). Agent specs are translated as in ``ai.ladder.make_agent``:

- ``('random',)``                                 -> random mover
- ``('material', depth)``                         -> alpha-beta + benchmark_eval
- ``('expert', depth)``                           -> alpha-beta + expert eval (Rust only)
- ``('neat', genome_bytes, config_path, depth)``  -> alpha-beta + compiled network

Games are not move-for-move identical to the Python engine (root
tie-breaking and the random mover use the Rust PRNG), but rules, hashing,
evaluation and search values are; see ``tests/test_rust_engine.py``.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import random

import checkers_rs

from ai.arena import (ADJUDICATE_MATERIAL, EVALUATION_PROTOCOL_VERSION,
                      _agent_descriptor)
from ai.ladder import load_neat_config
from ai.value_net import FastFeedForwardNetwork
from checkers.game import CheckersGame

ENGINE_VERSION = "rust-v1"
_AGENT_CACHE: dict[bytes, checkers_rs.Agent] = {}
_AGENT_CACHE_MAX = 4096


def pos_tuple(pos) -> tuple:
    return (pos.m1, pos.k1, pos.m2, pos.k2, pos.turn, pos.hmc)


def compile_network(genome, config) -> tuple[int, int, list]:
    """Return ``(size, output, steps)`` for ``checkers_rs.Agent.network``."""
    net = FastFeedForwardNetwork.create(genome, config)
    gc = config.genome_config
    act_names = {fn: name for name, fn in gc.activation_defs.functions.items()}
    sum_fn = gc.aggregation_function_defs.get("sum")
    steps = []
    for target, act_fn, agg_fn, bias, response, inputs in net.eval_steps:
        if agg_fn is not sum_fn:
            raise ValueError("Rust backend supports only sum aggregation")
        steps.append((target, act_names[act_fn], float(bias), float(response),
                      [(src, float(w)) for src, w in inputs]))
    return net.size, net.output_idx, steps


def network_agent(genome, config, depth: int, max_seconds=None) -> checkers_rs.Agent:
    size, output, steps = compile_network(genome, config)
    return checkers_rs.Agent.network(depth, size, output, steps, max_seconds)


def make_rust_agent(spec: tuple) -> checkers_rs.Agent:
    kind = spec[0]
    if kind == "random":
        return checkers_rs.Agent.random()
    if kind == "material":
        return checkers_rs.Agent.benchmark(spec[1])
    if kind == "expert":
        return checkers_rs.Agent.expert(spec[1])
    if kind == "neat":
        key = hashlib.sha256(pickle.dumps(spec)).digest()
        agent = _AGENT_CACHE.get(key)
        if agent is None:
            _, genome_bytes, config_path, depth = spec
            agent = network_agent(pickle.loads(genome_bytes),
                                  load_neat_config(config_path), depth)
            if len(_AGENT_CACHE) >= _AGENT_CACHE_MAX:
                _AGENT_CACHE.clear()
            _AGENT_CACHE[key] = agent
        return agent
    raise ValueError(f"Unknown agent spec: {spec!r}")


def play_task_rust(task):
    """Rust-engine equivalent of ``ai.arena.play_task``."""
    game = CheckersGame(initial_pos=task.initial_pos, initial_moves=task.initial_moves)
    plies = len(game.move_history)
    if task.opening_plies > 0:
        rng = random.Random(task.seed)
        for _ in range(task.opening_plies):
            if game.is_game_over() or plies >= task.max_plies:
                break
            game.make_engine_move(rng.choice(game.engine_moves()))
            plies += 1
    opening_moves = [{"fr": mv.fr, "to": mv.to, "cap": mv.cap, "path": list(mv.path)}
                     for mv in game.move_history]
    (winner, reason, plies, mat, moves, final, compute_p1,
     compute_p2) = checkers_rs.play_game(
        make_rust_agent(task.spec_p1), (task.seed * 2 + 1) & 0xFFFFFFFF,
        make_rust_agent(task.spec_p2), (task.seed * 2 + 2) & 0xFFFFFFFF,
        pos_tuple(game.position), list(game.hash_history), plies, task.max_plies)
    if winner < 0:
        winner = 0
        if task.adjudicate and mat >= ADJUDICATE_MATERIAL:
            winner, reason = 1, "material_adjudication"
        elif task.adjudicate and mat <= -ADJUDICATE_MATERIAL:
            winner, reason = 2, "material_adjudication"
    strict = 1.0 if winner == 1 else (0.0 if winner == 2 else 0.5)
    shaped = strict if winner != 0 else 0.5 + 0.1 * math.tanh(mat / 300.0)
    m1, k1, m2, k2, turn, hmc, h = final
    return {
        "winner": winner, "p1_strict": strict, "p1_shaped": shaped, "plies": plies,
        "mat": mat, "reason": reason,
        "moves": opening_moves + [{"fr": fr, "to": to, "cap": cap, "path": list(path)}
                                  for fr, to, cap, path in moves],
        "final_position": {"m1": m1, "k1": k1, "m2": m2, "k2": k2, "turn": turn,
                           "hmc": hmc, "hash": h},
        "meta": task.meta, "protocol": EVALUATION_PROTOCOL_VERSION, "engine": ENGINE_VERSION,
        "seed": task.seed, "max_plies": task.max_plies, "adjudicate": task.adjudicate,
        "agent_p1": _agent_descriptor(task.spec_p1),
        "agent_p2": _agent_descriptor(task.spec_p2),
        "compute_p1": {"search_nodes": compute_p1[0], "network_evaluations": compute_p1[1]},
        "compute_p2": {"search_nodes": compute_p2[0], "network_evaluations": compute_p2[1]},
    }
