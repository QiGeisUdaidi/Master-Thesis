import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from database import connect, require_database_initialized
from experiment import load_experiment, validate_loaded_experiment
from research_exports import FACTOR_FIELDS, build_factor_rows, build_wide_rows, wide_fields, write_csv
from rubric import load_rubric


def main():
    data = load_experiment()
    errors = validate_loaded_experiment(data)
    if errors:
        raise SystemExit("Experiment validation failed; export aborted:\n" + "\n".join(errors))
    rubric = load_rubric()
    require_database_initialized()
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ratings_path = config.EXPORTS_DIR / "human_evaluation_all_ratings.csv"
    factors_path = config.EXPORTS_DIR / "human_evaluation_factor_ratings.csv"
    profiles_path = config.EXPORTS_DIR / "evaluator_profiles_anonymized.csv"
    connection = connect()
    try:
        wide_rows = build_wide_rows(connection, data, rubric)
        factor_rows = build_factor_rows(connection, data, rubric)
        profiles = connection.execute(
            """SELECT p.evaluator_id, p.education_level, p.major_field, p.design_experience,
                      p.consent, p.created_at, p.updated_at,
                      (SELECT COUNT(*) FROM rating_summaries r WHERE r.evaluator_id=p.evaluator_id AND r.rubric_version=?) AS rating_count,
                      (SELECT COUNT(*) FROM ratings r WHERE r.evaluator_id=p.evaluator_id) AS legacy_rating_count
               FROM evaluator_profiles p ORDER BY p.evaluator_id""",
            (config.RUBRIC_VERSION,),
        ).fetchall()
    finally:
        connection.close()
    write_csv(ratings_path, wide_fields(rubric), wide_rows)
    write_csv(factors_path, FACTOR_FIELDS, factor_rows)
    profile_fields = [
        "evaluator_id", "education_level", "major_field", "design_experience",
        "consent", "rating_count", "legacy_rating_count", "created_at", "updated_at",
    ]
    write_csv(profiles_path, profile_fields, [dict(row) for row in profiles])
    print(f"Exported {len(wide_rows)} wide rating rows to {ratings_path}")
    print(f"Exported {len(factor_rows)} factor rows to {factors_path}")
    print(f"Exported {len(profiles)} anonymized profiles to {profiles_path}")


if __name__ == "__main__":
    main()
