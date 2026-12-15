import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from experiment import file_sha256


def generate(seed=config.RANDOM_SEED):
    rng = random.Random(seed)
    requirement_ids = list(range(1, 51))
    selected = sorted(rng.sample(requirement_ids, config.REQUIREMENT_COUNT))
    models = list(config.SELECTED_MODELS.items())

    missing = []
    for requirement_id in requirement_ids:
        path = config.REQUIREMENTS_DIR / f"{requirement_id}.txt"
        if not path.is_file():
            missing.append(str(path))
    for _, folder in models:
        for requirement_id in requirement_ids:
            path = config.SCREENSHOTS_DIR / folder / f"{requirement_id}.png"
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise RuntimeError("Source data is incomplete:\n" + "\n".join(missing))

    mapping_rows = []
    lookup = {}
    sequence = 1
    for requirement_id in selected:
        for model_index, (model_name, model_folder) in enumerate(models):
            gui_id = f"GUI_{sequence:03d}"
            row = {
                "gui_id": gui_id,
                "requirement_id": requirement_id,
                "model_name": model_name,
                "model_folder": model_folder,
                "screenshot_file": f"{requirement_id}.png",
                "requirement_path": str((config.REQUIREMENTS_DIR / f"{requirement_id}.txt").resolve()),
                "screenshot_path": str((config.SCREENSHOTS_DIR / model_folder / f"{requirement_id}.png").resolve()),
            }
            mapping_rows.append(row)
            lookup[(requirement_id, model_index)] = gui_id
            sequence += 1

    assignments = []
    for requirement_index, requirement_id in enumerate(selected):
        rotation = (requirement_index * 3) % 10
        per_evaluator = {}
        for evaluator_index, evaluator_id in enumerate(config.EVALUATORS):
            model_indices = [((evaluator_index + rotation + offset) % 10) for offset in (0, 1, 2)]
            rng.shuffle(model_indices)
            per_evaluator[evaluator_id] = model_indices
        for evaluator_id, model_indices in per_evaluator.items():
            for session_number, model_index in enumerate(model_indices, start=1):
                assignments.append({
                    "evaluator_id": evaluator_id,
                    "gui_id": lookup[(requirement_id, model_index)],
                    "requirement_id": requirement_id,
                    "session_number": session_number,
                    "presentation_order": 0,
                })

    for evaluator_id in config.EVALUATORS:
        for session_number in range(1, 4):
            subset = [row for row in assignments if row["evaluator_id"] == evaluator_id and row["session_number"] == session_number]
            rng.shuffle(subset)
            for order, row in enumerate(subset, start=1):
                row["presentation_order"] = order
    assignments.sort(key=lambda row: (row["evaluator_id"], row["session_number"], row["presentation_order"]))
    return selected, mapping_rows, assignments


def main():
    parser = argparse.ArgumentParser(description="Prepare the fixed human-evaluation experiment.")
    parser.add_argument("--force", action="store_true", help="Explicitly replace existing experiment files.")
    args = parser.parse_args()
    output = config.DATA_DIR
    outputs = [output / name for name in ("selected_requirements.json", "gui_mapping.csv", "assignments.csv", "experiment_config.json")]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.force:
        raise SystemExit("Experiment data already exists; refusing to overwrite. Use --force only intentionally.")
    output.mkdir(parents=True, exist_ok=True)
    selected, mapping_rows, assignments = generate()
    outputs[0].write_text(json.dumps(selected, indent=2), encoding="utf-8")
    with outputs[1].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_rows[0].keys())
        writer.writeheader(); writer.writerows(mapping_rows)
    with outputs[2].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=assignments[0].keys())
        writer.writeheader(); writer.writerows(assignments)
    metadata = {
        "random_seed": config.RANDOM_SEED,
        "requirements": 15,
        "models": 10,
        "guis": 150,
        "evaluators": 10,
        "ratings": 450,
        "sessions_per_evaluator": 3,
        "guis_per_session": 15,
        "assignment_algorithm": "rotating-3-regular-bipartite-v1",
        "assignment_sha256": file_sha256(outputs[2]),
    }
    outputs[3].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Selected requirement IDs: {', '.join(map(str, selected))}")
    print(f"Prepared reproducible experiment in {output}")


if __name__ == "__main__":
    main()
