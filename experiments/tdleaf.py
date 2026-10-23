"""TD-Leaf(lambda) self-play baseline on the same networks evolution uses.

    caffeinate -i python3 -u experiments/tdleaf.py \
        --config configs/phase0_fixed_linear.txt --out runs/tdleaf/d4/linear_s0 --seed 0

TD-Leaf (Baxter, Tridgell & Weaver 1998) applies TD(lambda) to the leaves of
the principal variations found by search. One network plays both sides at
``--depth``; after each game its weights move by

    alpha * sum_t grad J(leaf_t) * sum_{j>=t} lambda^(j-t) (J_{j+1} - J_j),

where J is the leaf value from player 1's view (network output for network
leaves, +-1 for mates, 0 for rule draws) and the final J is the game result.
Updates are averaged over a mini-batch of ``--batch`` games played in
parallel with the same weights.

The network is the fixed linear (36->1) or skip (36->8->1 plus direct
input->output) topology of the given NEAT config, with neat-python's
tanh(2.5 z) activations. Weights are written into a real genome, so every
evaluation tool (probes, matches, ``db_accuracy.py``) treats TD-Leaf and
evolved players identically.

Budget: ``--games`` training games (default 402,624 = what one 300-generation
evolution run plays). Progress is reported in evolution-equivalent
generations of ``--games-per-gen`` (1,344) games, and probes use the same
openings, opponents and seeds as ``phase0_learn.py``, so
``phase0_summary.py`` compares the two directly.

Safe to stop (Ctrl-C) or lose power at any time: the state is saved after
every batch and the run is deterministic, so rerunning the same command
continues exactly.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import math
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.features import encode  # noqa: E402
from ai.ladder import load_neat_config, neat_spec  # noqa: E402
from ai.openings import get_opening_by_id, get_training_openings  # noqa: E402
from ai.persist import atomic_pickle_dump_gzip, atomic_text_dump  # noqa: E402
from checkers.bitboard import Position  # noqa: E402
from checkers.game import CheckersGame  # noqa: E402
from experiments.phase0_learn import (PROBE_FIELDS, _csv_text, _ignore_sigint,  # noqa: E402
                                      gate_passed, probe, sample_positions, saturation)

CHECKPOINT_SCHEMA = "tdleaf-v1"
RESUMABLE_ARGS = {"workers"}
HISTORY_FIELDS = ["gen", "games", "batches", "p1_win", "draw", "p2_win", "plies",
                  "td_error", "weight_norm", "saturation", "elapsed_s"]
LEAF_EVAL, LEAF_MATE = 0, 1


class TDNet:
    """Flat parameter vector for the linear or skip topology of a config."""

    def __init__(self, template, theta=None, rng=None):
        self.template = template
        self.hidden = sorted(k for k in template.nodes if k != 0)
        n_in, n_h = 36, len(self.hidden)
        self.sizes = {"W1": n_in * n_h, "b1": n_h, "u": n_h, "d": n_in, "b": 1}
        size = sum(self.sizes.values())
        self.theta = theta if theta is not None else rng.normal(0.0, 0.1, size)
        if len(self.theta) != size:
            raise ValueError("parameter vector does not match the config topology")

    def parts(self, theta=None):
        theta, out, i = self.theta if theta is None else theta, {}, 0
        for name, n in self.sizes.items():
            out[name] = theta[i:i + n]
            i += n
        out["W1"] = out["W1"].reshape(len(self.hidden), 36)
        return out

    def value_and_grad(self, X: np.ndarray):
        """Values v (n,) and gradients dv/dtheta (n, P) for feature rows X."""
        p = self.parts()
        h = np.tanh(2.5 * (X @ p["W1"].T + p["b1"]))
        v = np.tanh(2.5 * (p["b"][0] + h @ p["u"] + X @ p["d"]))
        dz = 2.5 * (1.0 - v * v)
        dh = dz[:, None] * p["u"][None, :] * 2.5 * (1.0 - h * h)
        grad = np.concatenate([(dh[:, :, None] * X[:, None, :]).reshape(len(X), -1),
                               dh, dz[:, None] * h, dz[:, None] * X, dz[:, None]], axis=1)
        return v, grad

    def genome(self):
        g = copy.deepcopy(self.template)
        p = self.parts()
        g.nodes[0].bias = float(p["b"][0])
        for i in range(36):
            g.connections[(-(i + 1), 0)].weight = float(p["d"][i])
        for j, key in enumerate(self.hidden):
            g.nodes[key].bias = float(p["b1"][j])
            g.connections[(key, 0)].weight = float(p["u"][j])
            for i in range(36):
                g.connections[(-(i + 1), key)].weight = float(p["W1"][j, i])
        return g


def make_template(config):
    g = config.genome_type(0)
    g.configure_new(config.genome_config)
    expected = 36 * (1 + len(g.nodes) - 1) + (len(g.nodes) - 1)
    if any(n.response != 1.0 or n.activation != "tanh" for n in g.nodes.values()) \
            or len(g.connections) != expected:
        raise ValueError("TD-Leaf supports the fixed linear / skip tanh configs only")
    return g


# ---------------------------------------------------------------------------
# Self-play (worker processes)
# ---------------------------------------------------------------------------

def play_game(task):
    from ai.rust_backend import make_rust_agent, pos_tuple
    spec, seed, opening_id, random_plies, max_plies = task
    op = get_opening_by_id(opening_id)
    game = CheckersGame(initial_pos=op.position, initial_moves=op.move_history)
    rng = random.Random(seed)
    for _ in range(random_plies):
        if game.is_game_over():
            break
        game.make_engine_move(rng.choice(game.engine_moves()))
    winner, _, plies, records = make_rust_agent(spec).tdleaf_game(
        seed, pos_tuple(game.position), list(game.hash_history),
        len(game.move_history), max_plies)
    return winner, plies, records


def batch_tasks(spec, args, batch: int):
    rng = random.Random(f"tdleaf:{args.seed}:{batch}")
    pool = get_training_openings()
    return [(spec, rng.randrange(1 << 30), rng.choice(pool).id, args.random_plies,
             args.max_plies) for _ in range(args.batch)]


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------

def game_update(net: TDNet, winner: int, records, lam: float):
    """Return (sum_t grad_t * eligibility-weighted TD error, mean |TD error|)."""
    n = len(records)
    J = np.zeros(n + 1)
    J[n] = 1.0 if winner == 1 else (-1.0 if winner == 2 else 0.0)
    rows, idx, signs = [], [], []
    for t, (root_turn, value, leaf, kind) in enumerate(records):
        if kind == LEAF_EVAL:
            rows.append(encode(Position(*leaf)))
            idx.append(t)
            signs.append(1.0 if leaf[4] == 1 else -1.0)
        elif kind == LEAF_MATE:
            J[t] = np.sign(value) * (1.0 if root_turn == 1 else -1.0)
    grad = np.zeros((n, len(net.theta)))
    if rows:
        v, g = net.value_and_grad(np.asarray(rows))
        s = np.asarray(signs)
        J[idx] = s * v
        grad[idx] = s[:, None] * g
    d = J[1:] - J[:-1]
    elig = np.zeros(n)
    acc = 0.0
    for t in range(n - 1, -1, -1):
        acc = d[t] + lam * acc
        elig[t] = acc
    return grad.T @ elig, float(np.mean(np.abs(d))) if n else 0.0


# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="fixed linear or skip NEAT config")
    p.add_argument("--out", required=True, help="run directory (resumes if it exists)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--games", type=int, default=402_624, help="training game budget")
    p.add_argument("--games-per-gen", type=int, default=1344,
                   help="games per evolution-equivalent generation")
    p.add_argument("--depth", type=int, default=4, help="training search depth")
    p.add_argument("--alpha", type=float, default=1e-3, help="learning rate")
    p.add_argument("--lam", type=float, default=0.7, help="TD lambda")
    p.add_argument("--batch", type=int, default=28, help="games per update")
    p.add_argument("--random-plies", type=int, default=2,
                   help="random moves after the training opening, for diversity")
    p.add_argument("--max-plies", type=int, default=150)
    p.add_argument("--probe-every", type=int, default=5, help="in equivalent generations")
    p.add_argument("--probe-depth", type=int, default=4)
    p.add_argument("--probe-openings", type=int, default=8,
                   help="validation openings per probe (validation suite only)")
    p.add_argument("--probe-suite", choices=("validation", "ballots-dev"),
                   default="validation",
                   help="probe openings: 4-ply validation set or all 78 dev ballots")
    p.add_argument("--probe-expert", action="store_true",
                   help="also probe against the expert eval at depth 4 (measurement only)")
    p.add_argument("--gate-random", type=float, default=0.9)
    p.add_argument("--gate-material1", type=float, default=0.3)
    p.add_argument("--saturation-positions", type=int, default=200)
    p.add_argument("--workers", type=int, default=14)
    return p


def save(out: Path, args_dict, net: TDNet, state):
    atomic_pickle_dump_gzip({"schema": CHECKPOINT_SCHEMA, "args": args_dict,
                             "theta": net.theta, "state": state},
                            str(out / "checkpoint.pkl.gz"))
    atomic_text_dump(_csv_text(HISTORY_FIELDS, state["history"]), str(out / "history.csv"))
    atomic_text_dump(_csv_text(PROBE_FIELDS, state["probes"]), str(out / "probes.csv"))


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.config = str(Path(args.config).resolve())
    args.engine = "rust"  # probes reuse phase0_learn.probe
    args_dict = vars(args).copy()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pkl.gz"
    config = load_neat_config(args.config, fresh=True)
    template = make_template(config)

    if ckpt.exists():
        with gzip.open(ckpt, "rb") as f:
            payload = pickle.load(f)
        old = {k: v for k, v in payload["args"].items() if k not in RESUMABLE_ARGS}
        new = {k: v for k, v in args_dict.items() if k not in RESUMABLE_ARGS}
        if payload.get("schema") != CHECKPOINT_SCHEMA or old != new:
            diff = {k: (old.get(k), new.get(k)) for k in old.keys() | new.keys()
                    if old.get(k) != new.get(k)}
            raise SystemExit(f"Checkpoint does not match these arguments: {diff}")
        net = TDNet(template, theta=payload["theta"])
        state = payload["state"]
        print(f"Resuming {out} at {state['games']} games", flush=True)
    else:
        net = TDNet(template, rng=np.random.default_rng(args.seed))
        state = {"games": 0, "batch": 0, "elapsed": 0.0, "history": [], "probes": [],
                 "next_probe": 0, "next_row": 1, "window": [0, 0, 0, 0, 0, 0.0]}
        print(f"Started {out}", flush=True)
    sat_positions = sample_positions(args.saturation_positions)
    gpg = args.games_per_gen
    final_gen = (args.games - 1) // gpg

    executor = ProcessPoolExecutor(args.workers, initializer=_ignore_sigint)
    try:
        while state["games"] < args.games:
            t0 = time.time()
            spec = neat_spec(net.genome(), args.config, args.depth)
            n = min(args.batch, args.games - state["games"])
            tasks = batch_tasks(spec, args, state["batch"])[:n]
            results = list(executor.map(play_game, tasks))
            total = np.zeros(len(net.theta))
            w = state["window"]
            for winner, plies, records in results:
                delta, err = game_update(net, winner, records, args.lam)
                total += delta
                w[{1: 0, 2: 2}.get(winner, 1)] += 1
                w[3] += plies
                w[4] += 1
                w[5] += err
            net.theta = net.theta + args.alpha * total / n
            state["games"] += n
            state["batch"] += 1
            state["elapsed"] += time.time() - t0
            gen = state["games"] // gpg
            line = None
            if gen >= state["next_row"] or state["games"] >= args.games:
                genome = net.genome()
                row = {"gen": gen - 1 if state["games"] < args.games else final_gen,
                       "games": state["games"], "batches": state["batch"],
                       "p1_win": w[0] / w[4], "draw": w[1] / w[4], "p2_win": w[2] / w[4],
                       "plies": w[3] / w[4], "td_error": w[5] / w[4],
                       # Exactly rounded: BLAS nrm2 (Accelerate) can differ in the
                       # last bit with array alignment, breaking replay checks.
                       "weight_norm": math.sqrt(math.fsum(net.theta * net.theta)),
                       "saturation": saturation(genome, config, sat_positions),
                       "elapsed_s": round(state["elapsed"], 1)}
                state["history"].append(row)
                state["next_row"] = gen + 1
                state["window"] = [0, 0, 0, 0, 0, 0.0]
                line = (f"gen {row['gen']:4d}  games={row['games']}  draw={row['draw']:.2f} "
                        f"plies={row['plies']:.0f}  td={row['td_error']:.3f}  "
                        f"|w|={row['weight_norm']:.2f}  sat={row['saturation']:.2f}")
                probe_gen = row["gen"]
                if probe_gen >= state["next_probe"] or state["games"] >= args.games:
                    result = probe(neat_spec(genome, args.config, args.probe_depth), args,
                                   executor, probe_gen)
                    passed = gate_passed(result, args)
                    prow = {"gen": probe_gen, "probe_depth": args.probe_depth,
                            "gate": int(passed)}
                    for r, res in result.items():
                        prow.update({f"{r}_{k}": v for k, v in res.items()})
                    state["probes"].append(prow)
                    state["next_probe"] = probe_gen + args.probe_every
                    line += "  | probe d{}: ".format(args.probe_depth) + " ".join(
                        f"{r}={res['score']:.2f}({res['w']}-{res['d']}-{res['l']})"
                        for r, res in result.items()) + ("  GATE PASSED" if passed else "")
                    atomic_pickle_dump_gzip(genome, str(out / "latest_champion.pkl.gz"))
            save(out, args_dict, net, state)
            if line:
                print(line, flush=True)
        print(f"Done: {state['games']} games.", flush=True)
        return 0
    except KeyboardInterrupt:
        print(f"\nPaused at {state['games']} games. Rerun the same command to resume.",
              flush=True)
        return 130
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    sys.exit(main())
