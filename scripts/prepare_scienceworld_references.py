"""Generate canonical reference-action lengths on CPU for fixed ScienceWorld cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_system.environments.env_package.scienceworld.catalog import (  # noqa: E402
    CATALOG_NAME, close_environment, configure_runtime, load_catalog,
)


def case_key(case):
    return f"{case['task']}:{case['variation']}"


def measure(cases, simplifications):
    env = None
    results = {}
    failures = {}
    # Reference generation can use substantially more JVM heap than ordinary reset/step.
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xms16m -Xmx512m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC")
    try:
        for case in cases:
            key = case_key(case)
            try:
                if env is None:
                    env = configure_runtime()()
                env.load(case["task"], case["variation"], simplifications, generateGoldPath=True)
                actions = env.get_gold_action_sequence()
                results[key] = len(actions) if actions and not actions[0].startswith("ERROR:") else None
            except Exception as exc:
                results[key] = None
                failures[key] = f"{type(exc).__name__}: {str(exc)[:300]}"
                if env is not None:
                    try:
                        close_environment(env)
                    except Exception:
                        pass
                env = None
    finally:
        if env is not None:
            try:
                close_environment(env)
            except Exception as exc:
                print(f"Reference JVM cleanup: {exc}", file=sys.stderr, flush=True)
    return results, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["monitor", "test", "train"], nargs="+", default=["monitor", "test"])
    parser.add_argument("--train-per-task", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    catalog_path = args.data / CATALOG_NAME
    catalog = load_catalog(catalog_path)
    output = args.data / "reference_lengths.json"
    digest = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    result = {"catalog_sha256": digest, "lengths": {}, "source": "ScienceWorld generateGoldPath"}
    if output.exists():
        result = json.loads(output.read_text())
        if result["catalog_sha256"] != digest:
            raise ValueError("Reference lengths belong to a different task catalog")
    cases = []
    for split in args.split:
        counts = {}
        for case in catalog[split]:
            task = case["task"]
            if split == "train" and counts.get(task, 0) >= args.train_per_task:
                continue
            counts[task] = counts.get(task, 0) + 1
            if case_key(case) not in result["lengths"]:
                cases.append(case)
    if not cases:
        print("All requested cases have recorded reference lengths.")
        return
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    # Short shards allow progress to be saved before all JVMs finish.
    chunks = [cases[i:i + 8] for i in range(0, len(cases), 8)]
    from concurrent.futures import as_completed
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(measure, chunk, catalog["simplifications"]) for chunk in chunks]
        complete = 0
        for future in as_completed(futures):
            measured, failures = future.result()
            result["lengths"].update(measured)
            result.setdefault("failures", {}).update(failures)
            complete += len(measured)
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            temporary.replace(output)
            print(f"Reference lengths: {complete}/{len(cases)} ({len(failures)} errors in shard)", flush=True)


if __name__ == "__main__":
    main()
