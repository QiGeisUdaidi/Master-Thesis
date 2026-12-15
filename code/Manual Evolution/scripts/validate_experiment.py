import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from experiment import load_experiment, validate_loaded_experiment
from scripts.prepare_experiment import generate


def main():
    parser = argparse.ArgumentParser(description="Validate fixed experiment artifacts without changing them.")
    parser.add_argument(
        "--reproduce-from-source", action="store_true",
        help="Also regenerate from the complete 50-requirement × 10-model source directories.",
    )
    args = parser.parse_args()
    data = load_experiment()
    errors = validate_loaded_experiment(data)
    if not errors and args.reproduce_from_source:
        if config.MAPPING_FILENAME != "gui_mapping.csv":
            errors.append("Source reproduction must use the source-of-truth gui_mapping.csv")
        else:
            try:
                regenerated_selected, regenerated_mapping, regenerated_assignments = generate(data["metadata"]["random_seed"])
            except RuntimeError as error:
                errors.append(str(error))
                regenerated_selected = regenerated_mapping = regenerated_assignments = None
            if regenerated_selected is not None:
                loaded_mapping = [data["mapping"][gui_id] for gui_id in sorted(data["mapping"])]
                loaded_assignments = [row for evaluator in sorted(data["assignments"]) for row in data["assignments"][evaluator]]
                if regenerated_selected != data["selected"] or regenerated_mapping != loaded_mapping or regenerated_assignments != loaded_assignments:
                    errors.append("Prepared files are not reproducible from the configured algorithm and seed")
    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("VALIDATION PASSED")
    print("15 requirements × 10 models = 150 GUIs")
    print("150 GUIs × 3 evaluators = 450 ratings")
    print("10 evaluators × 3 sessions × 15 GUIs = 450 ratings")


if __name__ == "__main__":
    main()
