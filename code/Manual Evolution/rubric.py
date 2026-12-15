import json
from pathlib import Path

import config


FACTOR_STATUSES = {"scored", "not_applicable", "cannot_assess"}
DIMENSION_STATUSES = {"complete", "incomplete", "not_applicable"}


class RubricValidationError(ValueError):
    pass


def load_rubric(path=None):
    rubric_path = Path(path or config.RUBRIC_PATH)
    if not rubric_path.is_file():
        raise RuntimeError(f"Rubric file is missing: {rubric_path}")
    data = json.loads(rubric_path.read_text(encoding="utf-8"))
    errors = []
    if data.get("rubric_version") != config.RUBRIC_VERSION:
        errors.append(f"rubric_version must be {config.RUBRIC_VERSION}")
    dimensions = data.get("dimensions", [])
    if [len(item.get("factors", [])) for item in dimensions] != [5, 3, 4, 4, 4]:
        errors.append("Rubric must contain factor counts 5, 3, 4, 4, 4")
    factor_ids = [factor.get("id") for dimension in dimensions for factor in dimension.get("factors", [])]
    if len(factor_ids) != 20 or len(set(factor_ids)) != 20:
        errors.append("Rubric must contain 20 unique factor IDs")
    for dimension in dimensions:
        if not all(dimension.get(key) for key in ("id", "name", "core_question", "evaluation_scope")):
            errors.append(f"Dimension metadata is incomplete: {dimension.get('id', '?')}")
        for factor in dimension.get("factors", []):
            if set(factor.get("rubric", {})) != {"1", "2", "3", "4", "5"}:
                errors.append(f"Factor {factor.get('id', '?')} must define exact 1-5 descriptors")
    if errors:
        raise RuntimeError("Invalid rubric data:\n" + "\n".join(errors))
    return data


def factor_lookup(rubric):
    return {
        factor["id"]: (dimension, factor)
        for dimension in rubric["dimensions"]
        for factor in dimension["factors"]
    }


def validate_and_calculate_submission(form, rubric, require_evidence=None):
    require_evidence = (
        config.REQUIRE_EVIDENCE
        if require_evidence is None
        else require_evidence
    )
    errors = []
    factor_results = []
    na_reasons = {}

    for dimension in rubric["dimensions"]:
        dimension_id = dimension["id"]
        dimension_na = form.get(f"{dimension_id}_dimension_status") == "not_applicable"
        dimension_reason = form.get(f"{dimension_id}_dimension_reason", "").strip()
        if dimension_na:
            if not dimension.get("dimension_na_allowed"):
                errors.append(f"{dimension_id} cannot be marked not applicable")
                continue
            if not dimension_reason:
                errors.append(f"{dimension_id} requires a reason when marked N/A")
                continue
            na_reasons[dimension_id] = dimension_reason

        for factor in dimension["factors"]:
            factor_id = factor["id"]
            evidence = form.get(f"{factor_id}_evidence", "").strip()
            reason = form.get(f"{factor_id}_reason", "").strip()
            if len(evidence) > config.EVIDENCE_LIMIT:
                errors.append(f"{factor_id} evidence exceeds {config.EVIDENCE_LIMIT} characters")
            if dimension_na:
                factor_results.append({
                    "dimension_id": dimension_id, "factor_id": factor_id,
                    "factor_status": "not_applicable", "factor_score": None,
                    "factor_evidence": evidence, "status_reason": dimension_reason,
                })
                continue

            choice = form.get(f"{factor_id}_choice", "").strip()
            status = ""
            score = None
            if choice.startswith("score_"):
                try:
                    score = int(choice.removeprefix("score_"))
                except ValueError:
                    score = None
                if score not in range(1, 6):
                    errors.append(f"{factor_id} has an invalid score")
                    continue
                status = "scored"
            elif choice == "cannot_assess":
                status = "cannot_assess"
            elif choice == "not_applicable":
                if not factor.get("not_applicable_allowed"):
                    errors.append(f"{factor_id} cannot be marked N/A under this rubric")
                    continue
                status = "not_applicable"
            else:
                errors.append(f"{factor_id} has not been answered")
                continue

            if status in {"not_applicable", "cannot_assess"} and not reason:
                errors.append(f"{factor_id} requires a reason for {status.replace('_', ' ')}")
            if status == "scored" and reason:
                errors.append(f"{factor_id} cannot store a status reason for a numeric score")
            if status == "scored" and require_evidence and not evidence:
                errors.append(f"{factor_id} requires evidence for a numeric score")
            factor_results.append({
                "dimension_id": dimension_id, "factor_id": factor_id,
                "factor_status": status, "factor_score": score,
                "factor_evidence": evidence, "status_reason": reason,
            })

    if errors:
        raise RubricValidationError("\n".join(errors))
    dimension_results, overall = calculate_results(rubric, factor_results, na_reasons)
    return factor_results, dimension_results, overall


def calculate_results(rubric, factor_results, na_reasons=None):
    na_reasons = na_reasons or {}
    by_dimension = {}
    for row in factor_results:
        by_dimension.setdefault(row["dimension_id"], []).append(row)

    dimension_results = []
    for dimension in rubric["dimensions"]:
        dimension_id = dimension["id"]
        rows = by_dimension.get(dimension_id, [])
        if len(rows) != len(dimension["factors"]):
            raise RubricValidationError(f"{dimension_id} does not contain every factor")
        if dimension_id in na_reasons:
            dimension_results.append({
                "dimension_id": dimension_id, "dimension_status": "not_applicable",
                "dimension_score": None, "provisional_mean": None,
                "status_reason": na_reasons[dimension_id],
            })
            continue
        scored = [row["factor_score"] for row in rows if row["factor_status"] == "scored"]
        cannot = [row for row in rows if row["factor_status"] == "cannot_assess"]
        if cannot:
            reason = "; ".join(f'{row["factor_id"]}: {row["status_reason"]}' for row in cannot)
            dimension_results.append({
                "dimension_id": dimension_id, "dimension_status": "incomplete",
                "dimension_score": None,
                "provisional_mean": sum(scored) / len(scored) if scored else None,
                "status_reason": reason,
            })
        elif scored:
            dimension_results.append({
                "dimension_id": dimension_id, "dimension_status": "complete",
                "dimension_score": sum(scored) / len(scored), "provisional_mean": None,
                "status_reason": "",
            })
        else:
            dimension_results.append({
                "dimension_id": dimension_id, "dimension_status": "not_applicable",
                "dimension_score": None, "provisional_mean": None,
                "status_reason": "All factors are not applicable.",
            })

    incomplete = [row for row in dimension_results if row["dimension_status"] == "incomplete"]
    complete = [row for row in dimension_results if row["dimension_status"] == "complete"]
    excluded = [row for row in dimension_results if row["dimension_status"] == "not_applicable"]
    reason_parts = []
    if incomplete:
        reason_parts.append("Incomplete dimensions: " + ", ".join(row["dimension_id"] for row in incomplete))
    if excluded:
        reason_parts.append("Excluded N/A dimensions: " + "; ".join(
            f'{row["dimension_id"]} ({row["status_reason"]})' for row in excluded
        ))
    if incomplete:
        overall = {
            "overall_status": "incomplete", "overall_score": None,
            "provisional_overall_mean": (
                sum(row["dimension_score"] for row in complete) / len(complete) if complete else None
            ),
            "status_reason": "; ".join(reason_parts),
        }
    elif complete:
        overall = {
            "overall_status": "complete",
            "overall_score": sum(row["dimension_score"] for row in complete) / len(complete),
            "provisional_overall_mean": None,
            "status_reason": "; ".join(reason_parts),
        }
    else:
        overall = {
            "overall_status": "not_applicable", "overall_score": None,
            "provisional_overall_mean": None,
            "status_reason": "; ".join(reason_parts) or "No applicable dimensions.",
        }
    return dimension_results, overall


def display_number(value):
    return "" if value is None else f"{value:.2f}"
