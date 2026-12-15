import csv
from pathlib import Path


IDENTITY_FIELDS = ["model_name", "model_folder", "screenshot_file"]
BASE_FIELDS = [
    "evaluator_id", "gui_id", "requirement_id", *IDENTITY_FIELDS,
    "session_number", "presentation_order", "rubric_version", "comment",
    "created_at", "updated_at", "overall_status", "overall_score",
    "provisional_overall_mean", "overall_status_reason",
]
LEGACY_FIELDS = [
    "legacy_layout_score", "legacy_requirement_coverage_score",
    "legacy_visual_design_score", "legacy_functional_representation_score",
    "legacy_usability_score",
]
FACTOR_FIELDS = [
    "evaluator_id", "gui_id", "requirement_id", *IDENTITY_FIELDS,
    "session_number", "presentation_order", "rubric_version",
    "dimension_id", "dimension_name", "factor_id", "factor_name",
    "factor_status", "factor_score", "factor_evidence", "status_reason",
    "created_at", "updated_at",
]


def wide_fields(rubric):
    fields = list(BASE_FIELDS)
    for dimension in rubric["dimensions"]:
        prefix = dimension["id"].lower()
        fields.extend([
            f"{prefix}_status", f"{prefix}_score",
            f"{prefix}_provisional_mean", f"{prefix}_status_reason",
        ])
    for dimension in rubric["dimensions"]:
        for factor in dimension["factors"]:
            prefix = factor["id"].lower()
            fields.extend([
                f"{prefix}_status", f"{prefix}_score",
                f"{prefix}_evidence", f"{prefix}_reason",
            ])
    fields.extend(LEGACY_FIELDS)
    return fields


def _mapping_row(mapping, gui_id):
    if not gui_id:
        raise RuntimeError("Export aborted: a rating is missing gui_id")
    row = mapping.get(gui_id)
    if row is None:
        raise RuntimeError(f"Export aborted: gui_mapping.csv has no mapping for {gui_id}")
    missing = [field for field in IDENTITY_FIELDS if not row.get(field)]
    if missing:
        raise RuntimeError(f"Export aborted: mapping for {gui_id} is missing {', '.join(missing)}")
    return row


def build_wide_rows(connection, experiment, rubric):
    mapping = experiment["mapping"]
    rows = []
    summaries = connection.execute(
        "SELECT * FROM rating_summaries ORDER BY evaluator_id, session_number, presentation_order"
    ).fetchall()
    for summary in summaries:
        mapped = _mapping_row(mapping, summary["gui_id"])
        row = {field: summary[field] for field in (
            "evaluator_id", "gui_id", "requirement_id", "session_number",
            "presentation_order", "rubric_version", "comment", "created_at", "updated_at",
            "overall_status", "overall_score", "provisional_overall_mean",
        )}
        row["overall_status_reason"] = summary["status_reason"]
        row.update({field: mapped[field] for field in IDENTITY_FIELDS})
        dimensions = {
            item["dimension_id"]: item for item in connection.execute(
                "SELECT * FROM dimension_results WHERE evaluator_id=? AND gui_id=? AND rubric_version=?",
                (summary["evaluator_id"], summary["gui_id"], summary["rubric_version"]),
            )
        }
        factors = {
            item["factor_id"]: item for item in connection.execute(
                "SELECT * FROM factor_ratings WHERE evaluator_id=? AND gui_id=? AND rubric_version=?",
                (summary["evaluator_id"], summary["gui_id"], summary["rubric_version"]),
            )
        }
        for dimension in rubric["dimensions"]:
            result = dimensions.get(dimension["id"])
            if not result:
                raise RuntimeError(f"Export aborted: missing {dimension['id']} result for {summary['evaluator_id']} {summary['gui_id']}")
            prefix = dimension["id"].lower()
            row.update({
                f"{prefix}_status": result["dimension_status"],
                f"{prefix}_score": _two_decimals(result["dimension_score"]),
                f"{prefix}_provisional_mean": _two_decimals(result["provisional_mean"]),
                f"{prefix}_status_reason": result["status_reason"],
            })
            for factor in dimension["factors"]:
                result = factors.get(factor["id"])
                if not result:
                    raise RuntimeError(f"Export aborted: missing {factor['id']} for {summary['evaluator_id']} {summary['gui_id']}")
                factor_prefix = factor["id"].lower()
                row.update({
                    f"{factor_prefix}_status": result["factor_status"],
                    f"{factor_prefix}_score": "" if result["factor_score"] is None else result["factor_score"],
                    f"{factor_prefix}_evidence": result["factor_evidence"],
                    f"{factor_prefix}_reason": result["status_reason"],
                })
        row["overall_score"] = _two_decimals(row["overall_score"])
        row["provisional_overall_mean"] = _two_decimals(row["provisional_overall_mean"])
        rows.append(row)

    legacy = connection.execute(
        "SELECT * FROM ratings ORDER BY evaluator_id, session_number, presentation_order"
    ).fetchall()
    for rating in legacy:
        mapped = _mapping_row(mapping, rating["gui_id"])
        row = {
            "evaluator_id": rating["evaluator_id"], "gui_id": rating["gui_id"],
            "requirement_id": rating["requirement_id"],
            "session_number": rating["session_number"], "presentation_order": rating["presentation_order"],
            "rubric_version": rating["rubric_version"], "comment": rating["comment"],
            "created_at": rating["created_at"], "updated_at": rating["updated_at"],
        }
        row.update({field: mapped[field] for field in IDENTITY_FIELDS})
        for source, target in zip(
            ("layout_score", "requirement_coverage_score", "visual_design_score", "functional_representation_score", "usability_score"),
            LEGACY_FIELDS,
        ):
            row[target] = rating[source]
        rows.append(row)
    return rows


def build_factor_rows(connection, experiment, rubric):
    mapping = experiment["mapping"]
    dimension_names = {item["id"]: item["name"] for item in rubric["dimensions"]}
    factor_names = {
        factor["id"]: factor["name"]
        for dimension in rubric["dimensions"] for factor in dimension["factors"]
    }
    results = []
    rows = connection.execute(
        "SELECT * FROM factor_ratings ORDER BY evaluator_id, session_number, presentation_order, dimension_id, factor_id"
    ).fetchall()
    for rating in rows:
        mapped = _mapping_row(mapping, rating["gui_id"])
        if rating["dimension_id"] not in dimension_names or rating["factor_id"] not in factor_names:
            raise RuntimeError(f"Export aborted: unknown rubric ID {rating['dimension_id']} / {rating['factor_id']}")
        row = {field: rating[field] for field in (
            "evaluator_id", "gui_id", "requirement_id", "session_number",
            "presentation_order", "rubric_version", "dimension_id", "factor_id",
            "factor_status", "factor_score", "factor_evidence", "status_reason",
            "created_at", "updated_at",
        )}
        row.update({field: mapped[field] for field in IDENTITY_FIELDS})
        row["dimension_name"] = dimension_names[rating["dimension_id"]]
        row["factor_name"] = factor_names[rating["factor_id"]]
        row["factor_score"] = "" if row["factor_score"] is None else row["factor_score"]
        results.append(row)
    return results


def _two_decimals(value):
    return "" if value is None else f"{value:.2f}"


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
