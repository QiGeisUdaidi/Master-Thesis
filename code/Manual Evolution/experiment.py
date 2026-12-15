import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import config


REQUIRED_FILES = ("selected_requirements.json", "assignments.csv", "experiment_config.json")


def experiment_paths(data_dir=None):
    base = Path(data_dir or config.DATA_DIR)
    paths = {name: base / name for name in REQUIRED_FILES}
    paths["gui_mapping.csv"] = base / config.MAPPING_FILENAME
    return paths


def load_experiment(data_dir=None):
    paths = experiment_paths(data_dir)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError("Experiment is not prepared. Missing: " + ", ".join(missing))
    selected = json.loads(paths["selected_requirements.json"].read_text(encoding="utf-8"))
    metadata = json.loads(paths["experiment_config.json"].read_text(encoding="utf-8"))
    with paths["gui_mapping.csv"].open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        mapping_fields = {"gui_id", "requirement_id", "model_name", "model_folder", "screenshot_file", "requirement_path", "screenshot_path"}
        missing_fields = sorted(mapping_fields - set(reader.fieldnames or []))
        if missing_fields:
            raise RuntimeError("gui_mapping.csv is missing required columns: " + ", ".join(missing_fields))
        mapping_rows = list(reader)
    with paths["assignments.csv"].open(encoding="utf-8-sig", newline="") as handle:
        assignment_rows = list(csv.DictReader(handle))
    seen_ids = set()
    duplicate_ids = set()
    for row in mapping_rows:
        if not row.get("gui_id"):
            raise RuntimeError("gui_mapping.csv contains a row without gui_id")
        if row["gui_id"] in seen_ids:
            duplicate_ids.add(row["gui_id"])
        seen_ids.add(row["gui_id"])
        row["requirement_id"] = int(row["requirement_id"])
        for path_field in ("requirement_path", "screenshot_path"):
            source_path = Path(row[path_field])
            if not source_path.is_absolute():
                source_path = config.BASE_DIR / source_path
            row[path_field] = str(source_path.resolve())
    if duplicate_ids:
        raise RuntimeError("gui_mapping.csv contains duplicate GUI IDs: " + ", ".join(sorted(duplicate_ids)))
    mapping = {row["gui_id"]: row for row in mapping_rows}
    assignments = defaultdict(list)
    for row in assignment_rows:
        row["requirement_id"] = int(row["requirement_id"])
        row["session_number"] = int(row["session_number"])
        row["presentation_order"] = int(row["presentation_order"])
        assignments[row["evaluator_id"]].append(row)
    for rows in assignments.values():
        rows.sort(key=lambda row: (row["session_number"], row["presentation_order"]))
    return {"selected": selected, "metadata": metadata, "mapping": mapping, "assignments": dict(assignments), "data_dir": str(paths["assignments.csv"].parent)}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_loaded_experiment(data, verify_files=True):
    errors = []
    selected = data["selected"]
    mapping = data["mapping"]
    rows = [row for values in data["assignments"].values() for row in values]
    expected_models = set(config.SELECTED_MODELS)

    if len(selected) != 15 or len(set(map(int, selected))) != 15:
        errors.append("Requirements must contain exactly 15 unique IDs")
    if len(expected_models) != 10:
        errors.append("Exactly 10 configured models are required")
    if len(mapping) != 150:
        errors.append(f"GUIs must equal 150, found {len(mapping)}")
    model_counts = Counter(row["model_name"] for row in mapping.values())
    if set(model_counts) != expected_models or any(count != 15 for count in model_counts.values()):
        errors.append(f"Each of the 10 models must map to exactly 15 GUIs: {dict(model_counts)}")
    if len(rows) != 450:
        errors.append(f"Total assignments must equal 450, found {len(rows)}")
    if set(data["assignments"]) != set(config.EVALUATORS):
        errors.append("Assignments must contain exactly E01-E10")

    gui_counts = Counter(row["gui_id"] for row in rows)
    if any(count != 3 for count in gui_counts.values()) or len(gui_counts) != 150:
        errors.append("Each GUI must be assigned to exactly 3 evaluators")
    pairs = [(row["evaluator_id"], row["gui_id"]) for row in rows]
    if len(pairs) != len(set(pairs)):
        errors.append("Duplicate evaluator-GUI pair found")

    exposures = defaultdict(Counter)
    for evaluator in config.EVALUATORS:
        evaluator_rows = data["assignments"].get(evaluator, [])
        if len(evaluator_rows) != 45:
            errors.append(f"{evaluator} must have 45 GUIs")
        by_requirement = Counter(row["requirement_id"] for row in evaluator_rows)
        if set(by_requirement) != set(map(int, selected)) or any(value != 3 for value in by_requirement.values()):
            errors.append(f"{evaluator} must have exactly 3 GUIs per requirement")
        for session_number in range(1, 4):
            session_rows = [row for row in evaluator_rows if row["session_number"] == session_number]
            if len(session_rows) != 15:
                errors.append(f"{evaluator} session {session_number} must have 15 GUIs")
            requirement_ids = [row["requirement_id"] for row in session_rows]
            if len(set(requirement_ids)) != 15 or set(requirement_ids) != set(map(int, selected)):
                errors.append(f"{evaluator} session {session_number} must contain every selected requirement once")
            orders = sorted(row["presentation_order"] for row in session_rows)
            if orders != list(range(1, 16)):
                errors.append(f"{evaluator} session {session_number} presentation order is invalid")
        for row in evaluator_rows:
            mapped = mapping.get(row["gui_id"])
            if not mapped:
                errors.append(f"Unknown GUI ID in assignment: {row['gui_id']}")
                continue
            exposures[evaluator][mapped["model_name"]] += 1

    for evaluator, counts in exposures.items():
        if set(counts) != expected_models or max(counts.values()) - min(counts.values()) > 1:
            errors.append(f"{evaluator} model exposure is not balanced: {dict(counts)}")

    if len(mapping) != len(set(mapping)):
        errors.append("GUI IDs are not unique")
    for gui_id, row in mapping.items():
        if row["model_name"] not in expected_models:
            errors.append(f"{gui_id} has an unconfigured model")
        if not row.get("screenshot_file"):
            errors.append(f"{gui_id} is missing screenshot_file")
        elif config.MAPPING_FILENAME == "gui_mapping.csv" and Path(row["screenshot_path"]).name != row["screenshot_file"]:
            errors.append(f"{gui_id} screenshot_file does not match screenshot_path")
        if verify_files:
            if not Path(row["requirement_path"]).is_file():
                errors.append(f"Missing requirement: {row['requirement_path']}")
            if not Path(row["screenshot_path"]).is_file():
                errors.append(f"Missing screenshot: {row['screenshot_path']}")

    expected_hash = data["metadata"].get("assignment_sha256")
    actual_hash = file_sha256(experiment_paths(data.get("data_dir"))["assignments.csv"])
    if expected_hash != actual_hash:
        errors.append("Assignment reproducibility hash does not match")
    return errors
