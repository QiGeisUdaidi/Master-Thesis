import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Copy fixed experiment inputs into anonymous deployable paths.")
    parser.add_argument("--mapping", type=Path, default=config.DATA_DIR / "gui_mapping.csv")
    parser.add_argument("--force", action="store_true", help="Replace only previously packaged deployment files.")
    args = parser.parse_args()
    mapping_path = args.mapping.resolve()
    with mapping_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    required = {"gui_id", "requirement_id", "model_name", "model_folder", "screenshot_file", "requirement_path", "screenshot_path"}
    missing_columns = sorted(required - set(fields))
    if missing_columns:
        raise SystemExit("Mapping is missing columns: " + ", ".join(missing_columns))
    ids = [row["gui_id"] for row in rows]
    requirement_ids = {row["requirement_id"] for row in rows}
    problems = []
    if len(rows) != 150 or len(set(ids)) != 150:
        problems.append(f"expected 150 unique GUI IDs, found {len(rows)} rows and {len(set(ids))} unique IDs")
    if len(requirement_ids) != 15:
        problems.append(f"expected 15 requirements, found {len(requirement_ids)}")
    for row in rows:
        for field in ("requirement_path", "screenshot_path"):
            if not Path(row[field]).is_file():
                problems.append(f"missing {field} for {row['gui_id']}: {row[field]}")
    counts = Counter(row["requirement_id"] for row in rows)
    if any(value != 10 for value in counts.values()):
        problems.append(f"each requirement must map to 10 GUIs: {dict(counts)}")
    if problems:
        raise SystemExit("Deployment asset validation failed:\n" + "\n".join(problems))

    asset_root = config.ASSETS_DIR
    requirement_dir = asset_root / "requirements"
    screenshot_dir = asset_root / "screenshots"
    output_mapping = config.DATA_DIR / "gui_mapping_deploy.csv"
    manifest_path = asset_root / "manifest.json"
    targets = [output_mapping, manifest_path]
    if any(path.exists() for path in targets) and not args.force:
        raise SystemExit("Packaged files already exist. Use --force to replace only deployment copies.")
    requirement_dir.mkdir(parents=True, exist_ok=True)
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    copied_requirements = {}
    output_rows = []
    file_manifest = []
    for row in rows:
        requirement_id = row["requirement_id"]
        source_requirement = Path(row["requirement_path"])
        target_requirement = requirement_dir / f"{requirement_id}.txt"
        previous = copied_requirements.get(requirement_id)
        source_hash = sha256(source_requirement)
        if previous and previous != source_hash:
            raise SystemExit(f"Conflicting requirement files for requirement {requirement_id}")
        if not previous:
            shutil.copy2(source_requirement, target_requirement)
            copied_requirements[requirement_id] = source_hash
            file_manifest.append({"path": target_requirement.relative_to(config.BASE_DIR).as_posix(), "sha256": source_hash})
        source_screenshot = Path(row["screenshot_path"])
        target_screenshot = screenshot_dir / f"{row['gui_id']}.png"
        shutil.copy2(source_screenshot, target_screenshot)
        file_manifest.append({"path": target_screenshot.relative_to(config.BASE_DIR).as_posix(), "sha256": sha256(source_screenshot)})
        output = dict(row)
        output["requirement_path"] = target_requirement.relative_to(config.BASE_DIR).as_posix()
        output["screenshot_path"] = target_screenshot.relative_to(config.BASE_DIR).as_posix()
        output_rows.append(output)
    with output_mapping.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    manifest = {
        "source_mapping_sha256": sha256(mapping_path),
        "mapping_file": output_mapping.relative_to(config.BASE_DIR).as_posix(),
        "gui_count": len(output_rows),
        "requirement_count": len(copied_requirements),
        "files": file_manifest,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packaged {len(output_rows)} anonymous screenshots and {len(copied_requirements)} requirements.")
    print(f"Deployment mapping: {output_mapping}")


if __name__ == "__main__":
    main()
