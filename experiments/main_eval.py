"""Final evaluation of the main-run champions (PREREGISTRATION.md, main-v1).

    python3 experiments/main_eval.py --split test            # the one real run
    python3 experiments/main_eval.py --split dev --runs <smoke> --out <tmp> \\
        --allow-incomplete --openings 2                        # development only

Resumable: every finished game is appended (fsync) to ``games.jsonl`` and
skipped on rerun; stop with Ctrl-C at any time and rerun the same command.

Blocks, in order (``--blocks`` picks a subset):

- ``primary``    each champion vs expert, depth 4 (primary endpoint)
- ``depth``      each champion vs expert at depths 2, 6, 8 (depth 4 = primary)
- ``roundrobin`` every pair of {champions, expert, basic} at depth 4
- ``endgame``    6-piece endgame-DB move accuracy at depth 4

A *match* is an unordered pair of players at one depth: every ballot of the
split, both colours, 200-ply cap counted as a draw (no adjudication). A match
is played once and shared between blocks (the champion-vs-expert depth-4
match is both primary and round robin). Game seeds derive from the match key.

The test split may only be used with every run finished, no opening limit
and a clean git tree (evaluation code committed), and the manifest pins the
champions' SHA-256s so a resumed evaluation cannot silently mix inputs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import pickle
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.arena import pair_opening_tasks, run_tasks  # noqa: E402
from ai.ballots import BALLOT_SUITE_VERSION, get_ballot_openings  # noqa: E402
from ai.ladder import load_neat_config, neat_spec  # noqa: E402
from ai.persist import atomic_json_dump  # noqa: E402
from ai.rust_backend import network_agent, play_task_rust  # noqa: E402

EVAL_VERSION = "main-eval-v1"
CONDITIONS = ("evo_linear", "evo_skip", "evo_neat", "td_linear", "td_skip")
REFERENCES = {"expert": "expert", "basic": "material"}  # name -> agent spec kind
PRIMARY_DEPTH = 4
SWEEP_DEPTHS = (2, 6, 8)
MAX_PLIES = 200
BLOCKS = ("primary", "depth", "roundrobin", "endgame")
ENDGAME = {"pieces": 6, "positions": 2000, "seed": 2026}


# Code that must be committed and unmodified before the test split is used.
FROZEN_CODE = ("experiments/main_eval.py", "experiments/main_analysis.py")
REGISTERED_SEEDS = tuple(range(100, 110))


def git_state(root: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    tracked = set(git("ls-files", "--", *FROZEN_CODE).splitlines())
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "eval_code_committed": (tracked == set(FROZEN_CODE)
                                    and not git("status", "--porcelain", "--", *FROZEN_CODE))}


def test_split_problems(git: dict, champions: list[dict], args) -> list[str]:
    """Reasons the test split may not be used (empty = allowed)."""
    problems = []
    if args.openings or args.allow_incomplete:
        problems.append("--openings / --allow-incomplete are development-only")
    if git["dirty"] or not git["eval_code_committed"]:
        problems.append(f"commit {', '.join(FROZEN_CODE)} (and any tracked changes) first")
    expected = {f"{c}_s{s}" for c in CONDITIONS for s in REGISTERED_SEEDS}
    got = {c["name"] for c in champions}
    if got != expected:
        problems.append(f"need exactly the {len(expected)} registered runs "
                        f"(missing {len(expected - got)}, unexpected {len(got - expected)})")
    return problems


def find_champions(runs: Path, allow_incomplete: bool) -> list[dict]:
    """Final champions of every ``<condition>_s<seed>`` run under ``runs``."""
    found = []
    for run in sorted(runs.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", run.name)
        if not (m and run.is_dir() and m.group(1) in CONDITIONS):
            continue
        log = runs / f"{run.name}.log"
        done = log.exists() and any(line.startswith("Done") for line in open(log))
        if not done and not allow_incomplete:
            raise SystemExit(f"{run.name} has not finished; refusing to evaluate")
        with gzip.open(run / "checkpoint.pkl.gz", "rb") as f:
            config = pickle.load(f)["args"]["config"]
        raw = gzip.open(run / "latest_champion.pkl.gz", "rb").read()
        found.append({"name": run.name, "condition": m.group(1), "seed": int(m.group(2)),
                      "config": config, "path": str(run / "latest_champion.pkl.gz"),
                      "sha256": hashlib.sha256(raw).hexdigest(), "finished": done})
    if not found:
        raise SystemExit(f"no runs found under {runs}")
    return found


def match_key(a: str, b: str, depth: int) -> tuple[str, str, int]:
    a, b = sorted((a, b))
    return a, b, depth


def plan_matches(champions: list[dict], blocks) -> list[tuple[str, str, int]]:
    names = [c["name"] for c in champions]
    keys = []
    if "primary" in blocks:
        keys += [match_key(n, "expert", PRIMARY_DEPTH) for n in names]
    if "depth" in blocks:
        keys += [match_key(n, "expert", d) for d in SWEEP_DEPTHS for n in names]
    if "roundrobin" in blocks:
        players = names + list(REFERENCES)
        keys += [match_key(a, b, PRIMARY_DEPTH) for a, b in itertools.combinations(players, 2)]
    return list(dict.fromkeys(keys))  # dedupe, keep order


def _seed(key) -> int:
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) & 0x3FFFFFFF


class Specs:
    """Agent specs by player name, genomes loaded once."""

    def __init__(self, champions):
        self.champions = {c["name"]: c for c in champions}
        self.genomes = {}

    def __call__(self, name: str, depth: int) -> tuple:
        if name in REFERENCES:
            return (REFERENCES[name], depth)
        c = self.champions[name]
        if name not in self.genomes:
            with gzip.open(c["path"], "rb") as f:
                self.genomes[name] = pickle.load(f)
        return neat_spec(self.genomes[name], c["config"], depth)


def game_tasks(key, specs, openings):
    a, b, depth = key
    return pair_opening_tasks(specs(a, depth), specs(b, depth), openings,
                              base_seed=_seed(key), max_plies=MAX_PLIES, adjudicate=False,
                              meta={"a": a, "b": b, "depth": depth})


def game_id(meta) -> tuple:
    return (meta["a"], meta["b"], meta["depth"], meta["opening_id"], meta["a_is_p1"])


def compact(record) -> dict:
    meta = record["meta"]
    p1 = record["p1_strict"]
    return {"a": meta["a"], "b": meta["b"], "depth": meta["depth"],
            "opening_id": meta["opening_id"], "a_is_p1": meta["a_is_p1"],
            "score_a": p1 if meta["a_is_p1"] else 1.0 - p1,
            "winner": record["winner"], "reason": record["reason"], "plies": record["plies"],
            "seed": record["seed"],
            "nodes_a": record["compute_p1" if meta["a_is_p1"] else "compute_p2"]["search_nodes"],
            "nodes_b": record["compute_p2" if meta["a_is_p1"] else "compute_p1"]["search_nodes"]}


def append_jsonl(path: Path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # torn final line after a power cut
                    break
    return rows


def play_games(keys, specs, openings, out: Path, workers: int, chunk: int):
    path = out / "games.jsonl"
    done = {game_id(r) for r in read_jsonl(path)}
    todo = [t for key in keys for t in game_tasks(key, specs, openings)
            if game_id(t.meta) not in done]
    total = len(done) + len(todo)
    print(f"games: {len(done)} done, {len(todo)} to play", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for i in range(0, len(todo), chunk):
            records = run_tasks(todo[i:i + chunk], ex, chunksize=1, play_fn=play_task_rust)
            append_jsonl(path, [compact(r) for r in records])
            print(f"  {total - len(todo) + i + len(records)}/{total}", flush=True)


def endgame(champions, out: Path, egdb: str):
    import checkers_rs

    from experiments.db_accuracy import sample_positions, score, set_digest

    path = out / "endgame.jsonl"
    done = {r["player"] for r in read_jsonl(path)}
    players = [c["name"] for c in champions] + list(REFERENCES)
    if all(p in done for p in players):
        return
    db = checkers_rs.Egdb(egdb, ENDGAME["pieces"])
    items = sample_positions(db, ENDGAME["pieces"], ENDGAME["positions"], ENDGAME["seed"],
                             False)
    digest = set_digest(items)
    by_name = {c["name"]: c for c in champions}
    for name in players:
        if name in done:
            continue
        if name in REFERENCES:
            agent = (checkers_rs.Agent.expert(PRIMARY_DEPTH) if name == "expert"
                     else checkers_rs.Agent.benchmark(PRIMARY_DEPTH))
        else:
            c = by_name[name]
            with gzip.open(c["path"], "rb") as f:
                agent = network_agent(pickle.load(f), load_neat_config(c["config"]),
                                      PRIMARY_DEPTH)
        result = score(agent, items, ENDGAME["seed"])
        append_jsonl(path, [{"player": name, "depth": PRIMARY_DEPTH, "set_sha256": digest,
                             **result}])
        print(f"endgame {name}: error {result['error_rate']:.3f}", flush=True)


def check_manifest(out: Path, manifest: dict):
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        fixed = ("eval_version", "split", "openings", "ballot_suite", "champions")
        diff = [k for k in fixed if old.get(k) != manifest.get(k)]
        if diff:
            raise SystemExit(f"{out} was started with different inputs ({', '.join(diff)}); "
                             "use a new --out")
        manifest["started"] = old.get("started", manifest["started"])
        manifest["resumed_at_commits"] = sorted(
            set(old.get("resumed_at_commits", [])) | {manifest["git"]["commit"]})
    atomic_json_dump(manifest, str(path))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=Path("runs/main"))
    p.add_argument("--out", type=Path, default=Path("runs/main_eval"))
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--blocks", default=",".join(BLOCKS))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--chunk", type=int, default=280, help="games per durable write")
    p.add_argument("--egdb", default="egdb")
    p.add_argument("--openings", type=int, help="first N ballots only (development)")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="evaluate unfinished runs (development only)")
    args = p.parse_args(argv)
    blocks = [b for b in args.blocks.split(",") if b]
    if unknown := set(blocks) - set(BLOCKS):
        raise SystemExit(f"unknown blocks: {sorted(unknown)}")

    root = Path(__file__).resolve().parent.parent
    git = git_state(root)
    champions = find_champions(args.runs, args.allow_incomplete)
    if args.split == "test" and (problems := test_split_problems(git, champions, args)):
        raise SystemExit("refusing to use the test split:\n  " + "\n  ".join(problems))
    openings = get_ballot_openings(args.split, args.openings)
    args.out.mkdir(parents=True, exist_ok=True)
    from datetime import datetime, timezone
    check_manifest(args.out, {
        "eval_version": EVAL_VERSION, "split": args.split,
        "openings": [o.id for o in openings], "ballot_suite": BALLOT_SUITE_VERSION,
        "champions": [{k: c[k] for k in ("name", "condition", "seed", "sha256", "finished")}
                      for c in champions],
        "max_plies": MAX_PLIES, "primary_depth": PRIMARY_DEPTH, "sweep_depths": SWEEP_DEPTHS,
        "endgame": ENDGAME, "git": git, "started": datetime.now(timezone.utc).isoformat(),
    })
    print(f"{len(champions)} champions, {len(openings)} {args.split} ballots, "
          f"blocks {','.join(blocks)}", flush=True)
    try:
        keys = plan_matches(champions, blocks)
        if keys:
            play_games(keys, Specs(champions), openings, args.out, args.workers, args.chunk)
        if "endgame" in blocks:
            endgame(champions, args.out, args.egdb)
    except KeyboardInterrupt:
        print("\nPaused. Rerun the same command to resume.", flush=True)
        return 130
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
