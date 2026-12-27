"""Pinned ScienceWorld runtime and deterministic task-variation manifests."""

import json
import os
from pathlib import Path
import random
import subprocess
import sys

VERSION = "1.2.3"
CATALOG_NAME = "scienceworld_tasks.json"
MONITOR_COUNT = 128
TEST_COUNT = 500
DATA_ROOT = Path("/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta")
SIMPLIFICATIONS = ""
JAVA_OPTIONS = "-Xms16m -Xmx192m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC"


def configure_runtime():
    root = Path(os.environ.get("DATA_ROOT", str(DATA_ROOT)))
    runtime = Path(os.environ.get("SCIENCEWORLD_PYTHON_PATH", str(root / "runtime" / f"scienceworld-{VERSION}")))
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    java_home = os.environ.get("JAVA_HOME")
    if not java_home:
        jdk = root / "runtime" / "java11"
        if (jdk / "bin" / "java").is_file():
            java_home = str(jdk)
            os.environ["JAVA_HOME"] = java_home
    if java_home:
        java_bin = str(Path(java_home) / "bin")
        if java_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("JAVA_TOOL_OPTIONS", JAVA_OPTIONS)

    from scienceworld import ScienceWorldEnv
    from scienceworld.version import __version__

    if __version__ != VERSION:
        raise RuntimeError(f"ScienceWorld manifests require {VERSION}, got {__version__}")
    return ScienceWorldEnv


def close_environment(env):
    """Close the gateway and reap its JVM before releasing a worker."""
    process = env._gateway.java_process
    if process.poll() is None:
        try:
            env.close()
        finally:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def balanced_cases(official, split, count, seed):
    """Choose task-balanced, unique cases without crossing official folds."""
    rng = random.Random(seed)
    pools = []
    for task_id, (task, folds) in enumerate(sorted(official.items())):
        variations = list(folds[split])
        rng.shuffle(variations)
        pools.append((task_id, task, variations))
    cases = []
    while len(cases) < count:
        added = False
        for task_id, task, variations in pools:
            if variations:
                cases.append({"task_id": task_id, "task": task, "variation": variations.pop()})
                added = True
                if len(cases) == count:
                    break
        if not added:
            raise ValueError(f"Only {len(cases)} cases available in official {split} fold")
    return cases


def build_catalog():
    env = configure_runtime()()
    try:
        official = {}
        for task in sorted(env.get_task_names()):
            env.load(task, 0, SIMPLIFICATIONS)
            official[task] = {
                split: sorted(map(int, getter()))
                for split, getter in (
                    ("train", env.get_variations_train),
                    ("dev", env.get_variations_dev),
                    ("test", env.get_variations_test),
                )
            }
    finally:
        close_environment(env)
    train = [
        {"task_id": task_id, "task": task, "variation": variation}
        for task_id, (task, folds) in enumerate(sorted(official.items()))
        for variation in folds["train"]
    ]
    return {
        "version": VERSION,
        "simplifications": SIMPLIFICATIONS,
        "official_splits": official,
        "train": train,
        "monitor": balanced_cases(official, "dev", MONITOR_COUNT, 0),
        "test": balanced_cases(official, "test", TEST_COUNT, 1),
    }


def load_catalog(path):
    catalog = json.loads(Path(path).read_text())
    if catalog["version"] != VERSION:
        raise ValueError(f"Expected ScienceWorld catalog version {VERSION}")
    official = catalog["official_splits"]
    task_ids = {task: i for i, task in enumerate(sorted(official))}
    for task, folds in official.items():
        split_sets = [set(folds[split]) for split in ("train", "dev", "test")]
        if any(len(values) != len(folds[split]) for values, split in zip(split_sets, ("train", "dev", "test"))):
            raise ValueError(f"Duplicate official ScienceWorld variations: {task}")
        if len(set.union(*split_sets)) != sum(map(len, split_sets)):
            raise ValueError(f"Overlapping official ScienceWorld folds: {task}")
    for name, fold, expected in (("train", "train", sum(len(f["train"]) for f in official.values())),
                                 ("monitor", "dev", MONITOR_COUNT), ("test", "test", TEST_COUNT)):
        cases = catalog[name]
        keys = {(case["task"], case["variation"]) for case in cases}
        if len(cases) != expected or len(keys) != expected or any(
            case["task"] not in official or case["task_id"] != task_ids[case["task"]]
            or case["variation"] not in official[case["task"]][fold] for case in cases
        ):
            raise ValueError(f"Invalid ScienceWorld {name} task selection")
    return catalog
