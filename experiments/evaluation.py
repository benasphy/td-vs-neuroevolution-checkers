"""Durable, deterministic evaluation jobs. Never used to compute fitness."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import time
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import contextmanager
from pathlib import Path

from ai.arena import play_task
from ai.persist import atomic_json_dump
from ai.train_path_a import _source_descriptor


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evaluation_identity(*paths) -> dict:
    """Record evaluator code separately from the immutable training provenance."""
    return {
        "engine": _source_descriptor(),
        "evaluation_files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted(set(Path(__file__).parent.glob("*.py")) |
                                                {Path(p) for p in paths})},
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("neat-python", "numpy", "scipy", "matplotlib")},
    }


@contextmanager
def evaluation_lock(directory):
    """OS lock releases on interruption; unlike a sentinel, it cannot go stale."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Evaluation is already running: {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def freeze_manifest(path, manifest):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Evaluation manifest changed; use a new output directory: {path}")
    else:
        atomic_json_dump(manifest, str(path))


def _timed_game(task):
    start = time.monotonic()
    return play_task(task), time.monotonic() - start


def run_resumable(tasks, executor, directory, manifest, *, label="evaluation",
                  progress_every=8, heartbeat_seconds=15.0):
    """Save each completed game, resume exact tasks, and return input-order records.

    Futures are bounded and consumed in completion order so a slow game cannot
    hide or discard other completed games. Only unfinished games are replayed.
    """
    if progress_every <= 0 or heartbeat_seconds <= 0:
        raise ValueError("Progress interval and heartbeat must be positive")
    tasks = list(tasks)
    directory = Path(directory)
    ids = [hashlib.sha256(pickle.dumps(task, protocol=4)).hexdigest()
           for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate evaluation task IDs")
    with evaluation_lock(directory):
        freeze_manifest(directory / "manifest.json", {
            "job": manifest, "task_ids": ids})
        records = [None] * len(tasks)
        missing = []
        for index, task_id in enumerate(ids):
            path = directory / f"{task_id}.json"
            if not path.exists():
                missing.append(index)
                continue
            saved = json.loads(path.read_text())
            if (saved.get("task_sha256") != task_id or
                    saved.get("record_sha256") != json_sha256(saved.get("record"))):
                raise ValueError(f"Corrupt evaluation game: {path}")
            records[index] = saved["record"]
        resumed = len(tasks) - len(missing)
        print(f"{label}: {resumed}/{len(tasks)} saved; {len(missing)} remaining", flush=True)
        start = time.monotonic()
        completed = 0
        pending = {}
        remaining = iter(missing)
        # A small queue also makes Ctrl-C leave only a bounded amount of work.
        capacity = max(1, getattr(executor, "_max_workers", 1)) * 2

        def report():
            elapsed = time.monotonic() - start
            eta = ((len(missing) - completed) * elapsed / completed
                   if completed else None)
            estimate = f"~{eta / 60:.1f} min remaining" if eta is not None else "ETA pending"
            print(f"{label}: {resumed + completed}/{len(tasks)} games, "
                  f"{elapsed / 60:.1f} min elapsed, {estimate}", flush=True)

        try:
            while True:
                while len(pending) < capacity:
                    index = next(remaining, None)
                    if index is None:
                        break
                    pending[executor.submit(_timed_game, tasks[index])] = index
                if not pending:
                    break
                done, _ = wait(pending, timeout=heartbeat_seconds,
                               return_when=FIRST_COMPLETED)
                if not done:
                    report()
                for future in done:
                    index = pending.pop(future)
                    record, elapsed = future.result()
                    atomic_json_dump({
                        "task_sha256": ids[index], "record": record,
                        "record_sha256": json_sha256(record), "elapsed_s": elapsed,
                    }, str(directory / f"{ids[index]}.json"))
                    records[index] = record
                    completed += 1
                    if completed % progress_every == 0 or completed == len(missing):
                        report()
        finally:
            for future in pending:
                future.cancel()
        return records
