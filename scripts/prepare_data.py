"""Create simulator slot records offline; never download unrelated datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rows(dataset, split, count):
    for index in range(count):
        item = {"data_source": dataset, "prompt": [{"role": "user", "content": ""}],
                "ability": "agent", "extra_info": {"split": split, "index": index}}
        if split != "train":
            field = {"alfworld": "game_index", "webshop": "goal_index", "scienceworld": "task_index"}[dataset]
            item["env_kwargs"] = {field: index}
        yield item


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["alfworld", "webshop", "scienceworld"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new data directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {"train": 128, "monitor": 140 if args.dataset == "alfworld" else 128,
              "test": 140 if args.dataset == "alfworld" else 500}
    manifest = {"dataset": args.dataset, "env_seed": 0, "slots": counts, "files": {}}
    if args.dataset == "scienceworld":
        from agent_system.environments.env_package.scienceworld.catalog import CATALOG_NAME, build_catalog

        catalog = build_catalog()
        catalog_path = args.output / CATALOG_NAME
        catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
        manifest["scienceworld_catalog"] = {
            "version": catalog["version"], "simplifications": catalog["simplifications"],
            "counts": {split: len(catalog[split]) for split in counts},
            "sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        }
    for split, count in counts.items():
        path = args.output / f"{split}.parquet"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        pq.write_table(pa.Table.from_pylist(list(rows(args.dataset, split, count))), path)
        manifest["files"][split] = {"rows": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
