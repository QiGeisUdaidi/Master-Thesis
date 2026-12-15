import argparse
import json
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash


TEST_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

config.DATABASE_PATH = TEST_ROOT / "human_evaluation_test.db"
config.EXPORTS_DIR = TEST_ROOT / "exports"

from database import connect, initialize_database, transaction, utc_now
from experiment import load_experiment, validate_loaded_experiment
from research_exports import FACTOR_FIELDS, build_factor_rows, build_wide_rows, wide_fields, write_csv
from rubric import calculate_results, load_rubric


ACCOUNTS = (
    {
        "evaluator_id": "E001",
        "full_name": "Test Complete Evaluator",
        "pin": "1357",
        "education_level": "Doctorate",
        "major_field": "Human-Computer Interaction",
        "design_experience": "More than 5 years",
    },
    {
        "evaluator_id": "E002",
        "full_name": "Test Resume Evaluator",
        "pin": "2468",
        "education_level": "Master's",
        "major_field": "Software Engineering",
        "design_experience": "1–3 years",
    },
)


def factor_results_for(rubric, evaluator_id, session_number, position):
    factors = []
    na_reasons = {}
    d3_na = session_number == 1 and position == 1
    d2_unassessable = session_number == 1 and position == 2
    d4_na = session_number == 1 and position == 3
    if d4_na:
        na_reasons["D4"] = "Test example: the requirement does not explicitly specify a user action."

    for dimension_index, dimension in enumerate(rubric["dimensions"], start=1):
        for factor_index, factor in enumerate(dimension["factors"], start=1):
            factor_id = factor["id"]
            status = "scored"
            score = ((session_number + position + dimension_index + factor_index - 2) % 5) + 1
            reason = ""
            if d3_na and factor_id == "D3_F4":
                status = "not_applicable"
                score = None
                reason = "Test example: no comparable repeated similar components are visible."
            elif d2_unassessable and factor_id == "D2_F2":
                status = "cannot_assess"
                score = None
                reason = "Test example: visible text is not reliable enough to verify correctness."
            elif d4_na and dimension["id"] == "D4":
                status = "not_applicable"
                score = None
                reason = na_reasons["D4"]
            factors.append({
                "dimension_id": dimension["id"],
                "factor_id": factor_id,
                "factor_status": status,
                "factor_score": score,
                "factor_evidence": f"Synthetic test evidence for {evaluator_id} S{session_number} P{position} {factor_id}.",
                "status_reason": reason,
            })
    dimensions, overall = calculate_results(rubric, factors, na_reasons)
    return factors, dimensions, overall


def insert_profile(connection, account, now):
    normalized = " ".join(account["full_name"].split()).casefold()
    connection.execute(
        """INSERT INTO evaluator_profiles
        (evaluator_id, full_name, full_name_normalized, education_level, major_field,
         design_experience, gui_web_experience, software_testing_experience,
         ai_llm_experience, ui_ux_experience, consent, pin_hash, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
        (account["evaluator_id"], account["full_name"], normalized,
         account["education_level"], account["major_field"], account["design_experience"],
         account["design_experience"], "Test data", "Test data", "Test data",
         generate_password_hash(account["pin"]), now, now),
    )


def insert_rating(connection, rubric, assignment, evaluator_id, now):
    session_number = assignment["session_number"]
    position = assignment["presentation_order"]
    factors, dimensions, overall = factor_results_for(rubric, evaluator_id, session_number, position)
    connection.execute(
        """INSERT INTO rating_summaries
        (evaluator_id, gui_id, requirement_id, session_number, presentation_order,
         rubric_version, comment, overall_status, overall_score,
         provisional_overall_mean, status_reason, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (evaluator_id, assignment["gui_id"], assignment["requirement_id"], session_number,
         position, config.RUBRIC_VERSION, f"Synthetic test result S{session_number} P{position}.",
         overall["overall_status"], overall["overall_score"],
         overall["provisional_overall_mean"], overall["status_reason"], now, now),
    )
    for result in dimensions:
        connection.execute(
            """INSERT INTO dimension_results
            (evaluator_id, gui_id, rubric_version, dimension_id, dimension_status,
             dimension_score, provisional_mean, status_reason, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (evaluator_id, assignment["gui_id"], config.RUBRIC_VERSION,
             result["dimension_id"], result["dimension_status"], result["dimension_score"],
             result["provisional_mean"], result["status_reason"], now, now),
        )
    for result in factors:
        connection.execute(
            """INSERT INTO factor_ratings
            (evaluator_id, gui_id, requirement_id, session_number, presentation_order,
             rubric_version, dimension_id, factor_id, factor_status, factor_score,
             factor_evidence, status_reason, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (evaluator_id, assignment["gui_id"], assignment["requirement_id"], session_number,
             position, config.RUBRIC_VERSION, result["dimension_id"], result["factor_id"],
             result["factor_status"], result["factor_score"], result["factor_evidence"],
             result["status_reason"], now, now),
        )


def export_test_results(experiment, rubric):
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as connection:
        wide = build_wide_rows(connection, experiment, rubric)
        factors = build_factor_rows(connection, experiment, rubric)
        profiles = connection.execute(
            """SELECT evaluator_id, education_level, major_field, design_experience,
                      consent, created_at, updated_at,
                      (SELECT COUNT(*) FROM rating_summaries r
                       WHERE r.evaluator_id=p.evaluator_id AND r.rubric_version=?) AS rating_count,
                      0 AS legacy_rating_count
               FROM evaluator_profiles p ORDER BY evaluator_id""",
            (config.RUBRIC_VERSION,),
        ).fetchall()
    write_csv(config.EXPORTS_DIR / "human_evaluation_all_ratings.csv", wide_fields(rubric), wide)
    write_csv(config.EXPORTS_DIR / "human_evaluation_factor_ratings.csv", FACTOR_FIELDS, factors)
    profile_fields = ["evaluator_id", "education_level", "major_field", "design_experience",
                      "consent", "rating_count", "legacy_rating_count", "created_at", "updated_at"]
    write_csv(config.EXPORTS_DIR / "evaluator_profiles_anonymized.csv", profile_fields,
              [dict(row) for row in profiles])
    return len(wide), len(factors), len(profiles)


def main():
    parser = argparse.ArgumentParser(description="Generate isolated synthetic human-evaluation test data.")
    parser.add_argument("--force", action="store_true", help="Replace only the isolated test database and test CSVs.")
    args = parser.parse_args()
    if config.DATABASE_PATH.exists() and not args.force:
        raise SystemExit(f"Test database already exists: {config.DATABASE_PATH}\nUse --force to regenerate test data.")
    if config.DATABASE_PATH.exists():
        config.DATABASE_PATH.unlink()
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for csv_path in config.EXPORTS_DIR.glob("*.csv"):
        csv_path.unlink()

    experiment = load_experiment()
    errors = validate_loaded_experiment(experiment)
    if errors:
        raise SystemExit("Experiment validation failed:\n" + "\n".join(errors))
    rubric = load_rubric()
    initialize_database()
    now = utc_now()
    with transaction(immediate=True) as connection:
        for account in ACCOUNTS:
            insert_profile(connection, account, now)
        for assignment in experiment["assignments"]["E001"]:
            insert_rating(connection, rubric, assignment, "E001", now)
        for assignment in experiment["assignments"]["E002"]:
            if assignment["session_number"] == 1 or (
                assignment["session_number"] == 2 and assignment["presentation_order"] <= 4
            ):
                insert_rating(connection, rubric, assignment, "E002", now)
        for session_number in (1, 2, 3):
            connection.execute(
                """UPDATE rubric_sessions SET status='completed', locked=1,
                   started_at=?, completed_at=?
                   WHERE evaluator_id='E001' AND session_number=? AND rubric_version=?""",
                (now, now, session_number, config.RUBRIC_VERSION),
            )
        connection.execute(
            """UPDATE rubric_sessions SET status='completed', locked=1,
               started_at=?, completed_at=?
               WHERE evaluator_id='E002' AND session_number=1 AND rubric_version=?""",
            (now, now, config.RUBRIC_VERSION),
        )
        connection.execute(
            """UPDATE rubric_sessions SET status='in_progress', locked=0, started_at=?
               WHERE evaluator_id='E002' AND session_number=2 AND rubric_version=?""",
            (now, config.RUBRIC_VERSION),
        )

    wide_count, factor_count, profile_count = export_test_results(experiment, rubric)
    manifest = {
        "database": str(config.DATABASE_PATH),
        "rubric_version": config.RUBRIC_VERSION,
        "accounts": [
            {"full_name": row["full_name"], "pin": row["pin"], "state": state}
            for row, state in zip(ACCOUNTS, ("all 3 sessions complete", "session 1 complete; session 2 has 4/15 ratings"))
        ],
        "wide_rows": wide_count,
        "factor_rows": factor_count,
        "profile_rows": profile_count,
        "contains_examples": ["D3_F4 not_applicable", "D2_F2 cannot_assess", "D4 entire dimension not_applicable"],
    }
    (TEST_ROOT / "test_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
