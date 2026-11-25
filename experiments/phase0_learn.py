"""Phase 0 learning-feasibility trainer.

Question: can evolution in this codebase produce an evaluator that, under
depth-4 search, beats a random mover and takes points from material-d1?

Each generation every genome plays
- peer games: ``--peer`` random pairings, one training opening x both colors;
- champion games: ``--hof`` past generation champions shared by all genomes;
- anchor games: fixed opponents from ``--anchors`` (e.g. ``random:1,material1:2``
  = 1 opening vs random and 2 openings vs material-d1, both colors each),
  with openings and seeds shared by all genomes.
Fitness is the mean score (shaped draws by default). Every ``--probe-every``
generations the generation champion is probed at ``--probe-depth`` on the
validation openings against fixed rungs (measurement only).

Pause/resume: state is checkpointed atomically after every generation. Stop
with Ctrl-C (or lose power) and rerun the *same* command to resume from the
last completed generation; ``--generations`` may be raised to extend a run.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import csv
import gzip
import io
import os
import pickle
import random
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import neat  # noqa: E402

from ai.arena import pair_opening_tasks, run_tasks  # noqa: E402
from ai.features import encode  # noqa: E402
from ai.ladder import load_neat_config, neat_spec  # noqa: E402
from ai.ballots import get_ballot_openings  # noqa: E402
from ai.openings import get_training_openings, get_validation_openings  # noqa: E402
from ai.persist import atomic_pickle_dump_gzip, atomic_text_dump  # noqa: E402
from ai.value_net import ValueNetwork, phenotype_complexity  # noqa: E402
from checkers.game import CheckersGame  # noqa: E402

CHECKPOINT_SCHEMA = "phase0-v1"
OPPONENTS = {"random": ("random",), "material1": ("material", 1),
             "material2": ("material", 2), "material4": ("material", 4),
             "expert4": ("expert", 4)}
PROBE_RUNGS = ("random", "material1", "material2")
# Measurement only (--probe-expert); never a training opponent.
EXPERT_RUNG = "expert4"
# Arguments that may change between invocations without changing the run.
# "out" may change so a finished run can be copied and extended elsewhere.
RESUMABLE_ARGS = {"workers", "generations", "out"}


def parse_anchors(text: str) -> list[tuple[str, int]]:
    anchors = []
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, _, n = item.partition(":")
        if name not in OPPONENTS or not n.isdigit() or int(n) <= 0:
            raise ValueError(f"Bad anchor {item!r}; use e.g. random:1,material1:2")
        anchors.append((name, int(n)))
    return anchors


def _ignore_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


# ---------------------------------------------------------------------------
# Checkpointing (generation-exact, including neat-python's private counters)
# ---------------------------------------------------------------------------

def _take_counter(owner, attribute):
    counter = getattr(owner, attribute, None)
    if counter is None:
        return None
    value = next(counter)
    setattr(owner, attribute, count(value))
    return value


def save_checkpoint(path: str, pop: neat.Population, state: dict, args_dict: dict):
    species = copy.copy(pop.species)
    species_indexer = _take_counter(pop.species, "indexer")
    species.indexer = None
    species.reporters = None
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "args": args_dict,
        "generation": pop.generation,
        "population": pop.population,
        "species_set": species,
        "species_indexer": species_indexer,
        "node_indexer": _take_counter(pop.config.genome_config, "node_indexer"),
        "genome_indexer": _take_counter(pop.reproduction, "genome_indexer"),
        "ancestors": pop.reproduction.ancestors,
        "random_state": random.getstate(),
        "state": state,
    }
    atomic_pickle_dump_gzip(payload, path)


def load_checkpoint(path: str, config, args_dict: dict):
    with gzip.open(path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: unsupported checkpoint schema")
    defaults = vars(build_parser().parse_args(["--config", "-", "--out", "-"]))
    # Options added after a run started count as their defaults.
    old = {k: payload["args"].get(k, defaults[k]) for k in args_dict
           if k not in RESUMABLE_ARGS}
    new = {k: v for k, v in args_dict.items() if k not in RESUMABLE_ARGS}
    if old != new:
        diff = {k: (old.get(k), new.get(k)) for k in old.keys() | new.keys()
                if old.get(k) != new.get(k)}
        raise ValueError(f"Arguments differ from the checkpointed run: {diff}. "
                         "Use the original command or a new --out directory.")
    if payload["node_indexer"] is not None:
        config.genome_config.node_indexer = count(payload["node_indexer"])
    pop = neat.Population(config, (payload["population"], payload["species_set"],
                                   payload["generation"]))
    if payload["species_indexer"] is not None:
        pop.species.indexer = count(payload["species_indexer"])
    pop.species.reporters = pop.reporters
    if payload["genome_indexer"] is not None:
        pop.reproduction.genome_indexer = count(payload["genome_indexer"])
    pop.reproduction.ancestors = payload["ancestors"]
    random.setstate(payload["random_state"])
    return pop, payload["state"]


# ---------------------------------------------------------------------------
# Fitness and measurement
# ---------------------------------------------------------------------------

def _points_for_a(record, key):
    p1 = record[key]
    return p1 if record["meta"]["a_is_p1"] else 1.0 - p1


def build_tasks(genome_ids, specs, hof_specs, args, anchors, gen):
    rng = random.Random(f"phase0:{args.seed}:{gen}")
    pool = get_training_openings()
    tasks = []
    for round_index in range(args.peer):
        order = list(genome_ids)
        rng.shuffle(order)
        if len(order) % 2:
            order.append(rng.choice(order[:-1]))
        for a, b in zip(order[::2], order[1::2]):
            tasks += pair_opening_tasks(
                specs[a], specs[b], [rng.choice(pool)], rng.randrange(1 << 30),
                max_plies=args.max_plies, adjudicate=False,
                meta={"src": "peer", "a": a, "b": b, "round": round_index})
    opponents = [("hof", spec) for spec in rng.sample(hof_specs, min(args.hof, len(hof_specs)))]
    for name, n_openings in anchors:
        opponents += [(name, OPPONENTS[name])] * n_openings
    for src, opp_spec in opponents:
        opening, seed = rng.choice(pool), rng.randrange(1 << 30)
        for gid in genome_ids:
            tasks += pair_opening_tasks(
                specs[gid], opp_spec, [opening], seed, max_plies=args.max_plies,
                adjudicate=False, meta={"src": src, "a": gid, "b": None})
    if args.random_plies:
        # Random plies after the opening, the same for both colours of a pairing
        # (they come from the shared game seed), as in TD-Leaf training.
        tasks = [dataclasses.replace(t, opening_plies=args.random_plies) for t in tasks]
    return tasks


def score_records(records, genome_ids, key):
    points = {gid: [] for gid in genome_ids}
    by_source: dict[str, list[float]] = {}
    for rec in records:
        meta = rec["meta"]
        pa = _points_for_a(rec, key)
        points[meta["a"]].append(pa)
        by_source.setdefault(meta["src"], []).append(pa)
        if meta["b"] is not None:
            points[meta["b"]].append(1.0 - pa)
    fitness = {gid: (sum(p) / len(p) if p else 0.0) for gid, p in points.items()}
    source_means = {src: sum(v) / len(v) for src, v in by_source.items()}
    return fitness, source_means


def play_fn(engine: str):
    if engine == "rust":
        from ai.rust_backend import play_task_rust
        return play_task_rust
    return None


def probe_openings(args):
    # Pilot runs used the 4-ply validation openings; later runs use all 78
    # dev-half 3-move ballots (the test half is kept for final evaluation).
    if getattr(args, "probe_suite", "validation") == "ballots-dev":
        return get_ballot_openings("dev")
    return get_validation_openings(args.probe_openings)


def probe(spec, args, executor, gen):
    openings = probe_openings(args)
    results = {}
    rungs = PROBE_RUNGS + ((EXPERT_RUNG,) if getattr(args, "probe_expert", False) else ())
    for name in rungs:
        tasks = pair_opening_tasks(spec, OPPONENTS[name], openings,
                                   base_seed=900_000 + gen, max_plies=args.max_plies,
                                   adjudicate=False, meta={"src": name})
        records = run_tasks(tasks, executor, chunksize=1, play_fn=play_fn(args.engine))
        pts = [_points_for_a(r, "p1_strict") for r in records]
        results[name] = {"score": sum(pts) / len(pts),
                         "w": sum(p == 1.0 for p in pts), "d": sum(p == 0.5 for p in pts),
                         "l": sum(p == 0.0 for p in pts)}
    return results


def sample_positions(n: int, seed: int = 12345):
    rng = random.Random(seed)
    positions = []
    while len(positions) < n:
        game = CheckersGame()
        for _ in range(rng.randint(0, 60)):
            if game.is_game_over():
                break
            game.make_engine_move(rng.choice(game.engine_moves()))
        if not game.is_game_over():
            positions.append(game.position)
    return positions


def saturation(genome, config, positions) -> float:
    net = ValueNetwork(genome, config)._net
    return sum(abs(net.activate(encode(p))[0]) > 0.95 for p in positions) / len(positions)


# ---------------------------------------------------------------------------
# Output files (rewritten atomically from checkpointed state every generation)
# ---------------------------------------------------------------------------

HISTORY_FIELDS = ["gen", "best_fitness", "mean_fitness", "species", "pop",
                  "games", "peer", "hof", "random", "material1", "material2",
                  "material4", "best_nodes", "best_connections", "best_parameters",
                  "saturation", "elapsed_s"]
PROBE_FIELDS = ["gen", "probe_depth"] + [f"{r}_{k}" for r in PROBE_RUNGS + (EXPERT_RUNG,)
                                         for k in ("score", "w", "d", "l")] + ["gate"]


def _csv_text(fields, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_outputs(out: Path, state: dict):
    atomic_text_dump(_csv_text(HISTORY_FIELDS, state["history"]), str(out / "history.csv"))
    atomic_text_dump(_csv_text(PROBE_FIELDS, state["probes"]), str(out / "probes.csv"))


def gate_passed(result, args) -> bool:
    return (result["random"]["score"] >= args.gate_random
            and result["material1"]["score"] >= args.gate_material1)


# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="NEAT config file")
    p.add_argument("--out", required=True, help="run directory (resumes if it exists)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--generations", type=int, default=100)
    p.add_argument("--pop", type=int, default=96)
    p.add_argument("--depth", type=int, default=2, help="training search depth")
    p.add_argument("--peer", type=int, default=4, help="peer pairings per genome")
    p.add_argument("--hof", type=int, default=2, help="past champions per generation")
    p.add_argument("--hof-max", type=int, default=30)
    p.add_argument("--anchors", default="random:1,material1:2")
    p.add_argument("--score", choices=("shaped", "strict"), default="shaped")
    p.add_argument("--max-plies", type=int, default=150)
    p.add_argument("--random-plies", type=int, default=0,
                   help="random plies after each training opening (exploratory runs)")
    p.add_argument("--probe-every", type=int, default=5)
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
    p.add_argument("--workers", type=int, default=12, help="0 = run serially")
    p.add_argument("--engine", choices=("python", "rust"), default="python",
                   help="game engine (rust needs the checkers_rs module)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.config = str(Path(args.config).resolve())
    anchors = parse_anchors(args.anchors)
    args_dict = vars(args).copy()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pkl.gz"

    config = load_neat_config(args.config, fresh=True)
    config.pop_size = args.pop
    if ckpt.exists():
        pop, state = load_checkpoint(str(ckpt), config, args_dict)
        print(f"Resuming {out} at generation {pop.generation}")
    else:
        random.seed(args.seed)
        pop = neat.Population(config)
        state = {"history": [], "probes": [], "hof": [], "champions": {},
                 "gate_generation": None}
        save_checkpoint(str(ckpt), pop, state, args_dict)
        print(f"Started {out}")
    positions = sample_positions(args.saturation_positions)

    executor = (ProcessPoolExecutor(args.workers, initializer=_ignore_sigint)
                if args.workers > 0 else None)
    try:
        while pop.generation < args.generations:
            gen = pop.generation
            started = time.monotonic()
            info = {}

            def fitness_fn(genomes, cfg):
                ids = [gid for gid, _ in genomes]
                specs = {gid: neat_spec(g, args.config, args.depth) for gid, g in genomes}
                hof_specs = [neat_spec(g, args.config, args.depth) for g in state["hof"]]
                tasks = build_tasks(ids, specs, hof_specs, args, anchors, gen)
                records = run_tasks(tasks, executor, chunksize=4,
                                    play_fn=play_fn(args.engine))
                fitness, sources = score_records(records, ids, f"p1_{args.score}")
                for gid, g in genomes:
                    g.fitness = fitness[gid]
                best_id = max(ids, key=lambda gid: (fitness[gid], -gid))
                info.update(sources=sources, games=len(records),
                            best=copy.deepcopy(dict(genomes)[best_id]),
                            mean=sum(fitness.values()) / len(fitness), pop=len(ids))

            pop.run(fitness_fn, 1)
            best = info["best"]
            complexity = phenotype_complexity(best, config)
            row = {"gen": gen, "best_fitness": round(best.fitness, 4),
                   "mean_fitness": round(info["mean"], 4),
                   "species": len(pop.species.species), "pop": info["pop"],
                   "games": info["games"],
                   **{k: round(v, 4) for k, v in info["sources"].items()},
                   "best_nodes": complexity["nodes"],
                   "best_connections": complexity["connections"],
                   "best_parameters": complexity["parameters"],
                   "saturation": round(saturation(best, config, positions), 3)}
            state["champions"][gen] = best
            state["hof"] = (state["hof"] + [best])[-args.hof_max:]
            line = (f"gen {gen:4d}  best={row['best_fitness']:.3f} mean={row['mean_fitness']:.3f} "
                    + " ".join(f"{k}={v:.2f}" for k, v in sorted(info["sources"].items()))
                    + f"  params={row['best_parameters']} sat={row['saturation']:.2f}")
            if gen % args.probe_every == 0 or gen == args.generations - 1:
                result = probe(neat_spec(best, args.config, args.probe_depth),
                               args, executor, gen)
                passed = gate_passed(result, args)
                if passed and state["gate_generation"] is None:
                    state["gate_generation"] = gen
                state["probes"].append({"gen": gen, "probe_depth": args.probe_depth,
                                        "gate": int(passed),
                                        **{f"{r}_{k}": v for r, res in result.items()
                                           for k, v in res.items()}})
                line += "  | probe d{}: ".format(args.probe_depth) + " ".join(
                    f"{r}={res['score']:.2f}({res['w']}-{res['d']}-{res['l']})"
                    for r, res in result.items()) + ("  GATE PASSED" if passed else "")
            row["elapsed_s"] = round(time.monotonic() - started, 1)
            state["history"].append(row)
            save_checkpoint(str(ckpt), pop, state, args_dict)
            write_outputs(out, state)
            atomic_pickle_dump_gzip(best, str(out / "latest_champion.pkl.gz"))
            print(line + f"  ({row['elapsed_s']:.0f}s)", flush=True)
    except KeyboardInterrupt:
        print(f"\nPaused at generation {pop.generation}. "
              "Rerun the same command to resume.", flush=True)
        return 130
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
    gate = state["gate_generation"]
    print(f"Done: {args.generations} generations. Gate "
          + (f"first passed at generation {gate}." if gate is not None else "not passed."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
