"""Summarize three completed endpoint runs; never confuse smoke with accuracy."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(paths, allow_nonterminal=False):
    records = []
    for path in paths:
        launch = json.loads((path / "launch.json").read_text())
        status = json.loads((path / "exit.json").read_text())
        lines = (path / "validation.jsonl").read_text().splitlines()
        if status["returncode"] != 0 or launch["mode"] != "eval" or len(lines) != 1:
            raise ValueError(f"Not a completed endpoint evaluation: {path}")
        initial_model = bool(launch.get("initial_model", False))
        row = json.loads(lines[0])
        expected = 140 if launch["dataset"] == "alfworld" else 500
        endpoint = 250 if launch["dataset"] == "scienceworld" else 150
        expected_step = 0 if initial_model else (row["step"] if allow_nonterminal else endpoint)
        if row["step"] != expected_step or row["metrics"]["val/evaluated_cases"] != expected:
            raise ValueError(f"Expected step {expected_step} and {expected} cases: {path}")
        records.append({"launch": launch, "row": row, "inputs": json.loads((path / "inputs.json").read_text())})
    if sorted(item["launch"]["decode_seed"] for item in records) != [123, 456, 789]:
        raise ValueError("Require exactly decoding seeds 123, 456, 789")
    initial_flags = {bool(item["launch"].get("initial_model", False)) for item in records}
    if len(initial_flags) != 1:
        raise ValueError("Do not mix initial-model and trained-checkpoint evaluations")
    initial_model = initial_flags.pop()
    signatures = {(item["launch"]["dataset"],
                   "initial:" + str(Path(item["launch"]["model"]).resolve())
                   if initial_model else str(Path(item["launch"]["resume"]).resolve()),
                   item["inputs"]["validation_data"]["sha256"], item["inputs"]["model_config"]["sha256"]) for item in records}
    if len(signatures) != 1:
        raise ValueError("Use the same dataset, checkpoint, model configuration and task manifest for all seeds")
    if records[0]["launch"]["dataset"] == "scienceworld":
        catalog_hashes = {item["inputs"].get("scienceworld_catalog", {}).get("sha256") for item in records}
        reference_hashes = {item["inputs"].get("scienceworld_reference_lengths", {}).get("sha256") for item in records}
        if len(catalog_hashes) != 1 or None in catalog_hashes or len(reference_hashes) != 1:
            raise ValueError("ScienceWorld evaluation must use the same task catalog and reference lengths")
    if len({item["row"]["step"] for item in records}) != 1:
        raise ValueError("All decoding seeds must use the same checkpoint step")
    if initial_model:
        if any(item["inputs"].get("actor_weights") for item in records):
            raise ValueError("Initial-model evaluations must not load actor checkpoint weights")
    else:
        weight_signatures = {json.dumps(item["inputs"].get("actor_weights"), sort_keys=True) for item in records}
        if len(weight_signatures) != 1 or not records[0]["inputs"].get("actor_weights"):
            raise ValueError("Actor weights changed between evaluations")
    common_keys = set.intersection(*(set(item["row"]["metrics"]) for item in records))
    summary = {}
    for key in sorted(common_keys):
        if "success_rate" not in key and key not in {"val/scienceworld/task_score", "val/scienceworld/timeout_rate"}:
            continue
        values = [item["row"]["metrics"][key] for item in records]
        summary[key] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values), "per_seed": {
            str(item["launch"]["decode_seed"]): item["row"]["metrics"][key] for item in records}}
    return {"dataset": records[0]["launch"]["dataset"], "checkpoint_step": records[0]["row"]["step"],
            "initial_model": initial_model, "decoding_seeds": [123, 456, 789],
            "std_ddof": 1, "evaluated_cases_per_seed": expected, "metrics": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument("--allow-nonterminal", action="store_true",
                        help="Summarize a selected checkpoint that differs from the dataset's default endpoint")
    args = parser.parse_args()
    print(json.dumps(summarize(args.runs, allow_nonterminal=args.allow_nonterminal), indent=2))
