"""Exploratory robustness checks requested by reviewers (paper/REVISION_PLAN.md, B1-B3).

NOT preregistered. Written 2026-11-25, after the main results. Never touches
``runs/main_eval``. Only the ``exploratory`` block uses the test ballots, for
new runs that did not exist when the test results were seen.

    python3 experiments/robustness_eval.py                    # all blocks
    python3 experiments/robustness_eval.py --blocks devcap    # one block
    python3 experiments/robustness_eval.py --workers 4        # lighter load

Resumable: every finished game is appended (fsync) to ``<out>/games.jsonl``
and skipped on rerun. Stop with Ctrl-C (or kill) at any time and rerun the
same command to continue.

Blocks (all against the expert at depth 4, both colours, 200-ply cap, no
adjudication, exactly like the main evaluation):

- ``devcap``    the 50 champions on the 78 dev ballots. Training probes used
                a 150-ply cap; games here record their length, so the
                analysis can score them under both caps (B2).
- ``newset``    the 50 champions and the basic evaluation on a new set of
                100 openings drawn by a fixed seed (60 after 6 random plies,
                40 after 12), disjoint from all ballots (B3).
- ``popsample`` 10 genomes drawn by a fixed seed from the final population
                of each of the 30 evolution runs, on the dev ballots (B1).
- ``exploratory`` champions of the finished runs in ``runs/exploratory``
                (C1-C3), on the 78 test ballots, like the primary endpoint.
                Not in the default block list; rerun as runs finish.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.ballots import BALLOT_SUITE_VERSION, BallotOpening, get_ballot_openings  # noqa: E402
from ai.ladder import neat_spec  # noqa: E402
from ai.persist import atomic_json_dump  # noqa: E402
from checkers.bitboard import Position  # noqa: E402
from experiments.main_eval import (CONDITIONS, REGISTERED_SEEDS,  # noqa: E402
                                   find_champions, play_games)

ROBUST_VERSION = "robustness-v1"
BLOCKS = ("devcap", "newset", "popsample")
ALL_BLOCKS = BLOCKS + ("exploratory",)
NEWSET = {"seed": 20261125, "plies": ((6, 60), (12, 40))}
POPSAMPLE = {"seed": 20261125, "per_run": 10}
EVO = tuple(c for c in CONDITIONS if c.startswith("evo_"))


def _key(pos: Position) -> tuple:
    return (pos.m1, pos.k1, pos.m2, pos.k2, pos.turn)


def _pieces(pos: Position, player: int) -> int:
    men, kings = pos.material(player)
    return men + kings


def new_openings() -> list[BallotOpening]:
    """Random-play openings, equal material, no repeats, none on a ballot."""
    rng = random.Random(NEWSET["seed"])
    seen = {_key(o.position) for o in get_ballot_openings("all")}
    out = []
    for plies, count in NEWSET["plies"]:
        made = 0
        while made < count:
            pos, history = Position.initial(), []
            for _ in range(plies):
                moves = sorted(pos.legal_moves(), key=lambda m: (m.fr, m.to, m.cap, m.path))
                if not moves:
                    break
                mv = rng.choice(moves)
                history.append(mv)
                pos = pos.apply(mv)
            if (len(history) < plies or not pos.legal_moves() or _key(pos) in seen
                    or _pieces(pos, 1) != _pieces(pos, 2)):
                continue
            seen.add(_key(pos))
            name = " ".join(f"{32 - m.fr}-{32 - m.to}" for m in history)
            out.append(BallotOpening(f"new{plies}_{made:02d}", name, pos, tuple(history),
                                     suite=f"{ROBUST_VERSION}-newset"))
            made += 1
    return out


def population_sample(runs: Path) -> list[dict]:
    """``POPSAMPLE['per_run']`` genomes from each evolution run's final population."""
    players = []
    for cond in EVO:
        for seed in REGISTERED_SEEDS:
            run = runs / f"{cond}_s{seed}"
            with gzip.open(run / "checkpoint.pkl.gz", "rb") as f:
                ck = pickle.load(f)
            ids = sorted(ck["population"])
            rng = random.Random(f"{POPSAMPLE['seed']}/{run.name}")
            for gid in rng.sample(ids, POPSAMPLE["per_run"]):
                genome = ck["population"][gid]
                raw = pickle.dumps(genome)
                players.append({"name": f"{run.name}_g{gid}", "condition": cond, "seed": seed,
                                "config": ck["args"]["config"], "genome": genome,
                                "generation": ck["generation"],
                                "sha256": hashlib.sha256(raw).hexdigest()})
    return players


def exploratory_champions(root: Path) -> list[dict]:
    """Final champions of finished runs under ``root`` (one log line ``Done``)."""
    found = []
    for log in sorted(root.glob("*_s*.log")):
        run = log.with_suffix("")
        if (not any(line.startswith("Done") for line in open(log))
                or not (run / "latest_champion.pkl.gz").exists()):  # skipped runs
            continue
        with gzip.open(run / "checkpoint.pkl.gz", "rb") as f:
            ck = pickle.load(f)
        raw = gzip.open(run / "latest_champion.pkl.gz", "rb").read()
        cond, _, seed = run.name.rpartition("_s")
        found.append({"name": run.name, "condition": cond, "seed": int(seed),
                      "config": ck["args"]["config"],
                      "path": str(run / "latest_champion.pkl.gz"),
                      "sha256": hashlib.sha256(raw).hexdigest()})
    return found


class Specs:
    def __init__(self, players):
        self.players = {p["name"]: p for p in players}
        self.cache = {}

    def __call__(self, name: str, depth: int) -> tuple:
        if name == "expert":
            return ("expert", depth)
        if name == "basic":
            return ("material", depth)
        p = self.players[name]
        if "genome" not in p:
            if name not in self.cache:
                with gzip.open(p["path"], "rb") as f:
                    self.cache[name] = pickle.load(f)
            return neat_spec(self.cache[name], p["config"], depth)
        return neat_spec(p["genome"], p["config"], depth)


def run_block(block: str, champions, args) -> None:
    out = args.out / block
    out.mkdir(parents=True, exist_ok=True)
    if block == "devcap":
        players, openings = champions, get_ballot_openings("dev")
    elif block == "newset":
        players, openings = champions, new_openings()
    elif block == "popsample":
        players, openings = population_sample(args.runs), get_ballot_openings("dev")
    else:
        players, openings = exploratory_champions(args.exploratory), get_ballot_openings("test")
        if not players:
            print("[exploratory] no finished runs yet", flush=True)
            return
    names = [p["name"] for p in players] + (["basic"] if block == "newset" else [])
    manifest = {
        "version": ROBUST_VERSION, "block": block, "preregistered": False,
        "openings": [{"id": o.id, "moves": o.name} for o in openings],
        "ballot_suite": BALLOT_SUITE_VERSION,
        "players": [{k: p[k] for k in ("name", "condition", "seed", "sha256")}
                    for p in players],
        "opponent": "expert", "depth": 4, "max_plies": 200,
        "newset": NEWSET, "popsample": POPSAMPLE,
    }
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        same_players = (old["players"] == manifest["players"] if block != "exploratory"
                        else all(p in manifest["players"] for p in old["players"]))
        if old["openings"] != manifest["openings"] or not same_players:
            raise SystemExit(f"{out} was started with different inputs; use a new --out")
        manifest["started"] = old["started"]
    else:
        manifest["started"] = datetime.now(timezone.utc).isoformat()
    atomic_json_dump(manifest, str(path))
    keys = [tuple(sorted((n, "expert"))) + (4,) for n in names]
    print(f"[{block}] {len(names)} players x {len(openings)} openings x 2 colours",
          flush=True)
    play_games(keys, Specs(players), openings, out, args.workers, args.chunk)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=Path("runs/main"))
    p.add_argument("--out", type=Path, default=Path("runs/robustness"))
    p.add_argument("--exploratory", type=Path, default=Path("runs/exploratory"))
    p.add_argument("--blocks", default=",".join(BLOCKS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--chunk", type=int, default=120, help="games per durable write")
    args = p.parse_args(argv)
    blocks = [b for b in args.blocks.split(",") if b]
    if unknown := set(blocks) - set(ALL_BLOCKS):
        raise SystemExit(f"unknown blocks: {sorted(unknown)}")
    champions = find_champions(args.runs, allow_incomplete=False)
    try:
        for block in blocks:
            run_block(block, champions, args)
    except KeyboardInterrupt:
        print("\nPaused. Rerun the same command to resume.", flush=True)
        return 130
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
