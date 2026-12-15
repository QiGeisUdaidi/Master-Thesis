import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REQUIREMENTS_DIR = Path(r"C:\Users\14348\Desktop\Requirement")
SCREENSHOTS_DIR = Path(r"C:\Users\14348\Desktop\generated_screenshots_1")
EXPERIMENT_DATA_DIR = BASE_DIR / "experiment_data"
EXPORTS_DIR = BASE_DIR / "exports"
DATABASE_PATH = BASE_DIR / "human_evaluation.db"
RUBRIC_PATH = Path(os.environ.get("HUMAN_EVAL_RUBRIC_PATH", BASE_DIR / "rubrics" / "qi_lan_v2.json"))

RANDOM_SEED = 42
REQUIREMENT_COUNT = 15
EVALUATORS = [f"E{i:03d}" for i in range(1, 11)]

# Display name -> actual folder name under SCREENSHOTS_DIR.
SELECTED_MODELS = {
    "Qwen2.5-Coder 3B": "qwen2.5-coder_3b",
    "Qwen2.5-Coder 7B": "qwen2.5-coder_7b",
    "Qwen2.5-Coder 14B": "qwen2.5-coder_14b",
    "Qwen3 30B A3B Instruct 2507": "qwen3-30b-a3b-instruct-2507",
    "ChatGPT-5.6": "gpt-5.6",
    "Llama3.2 3B": "llama3.2_3b",
    "Llama3.1 8B": "llama3.1_8b",
    "Gemma3 4B": "gemma3_4b",
    "Gemma3 12B": "gemma3_12b",
    "Gemma4 31B IT": "gemma-4-31b-it",
}

SECRET_KEY = os.environ.get("HUMAN_EVAL_SECRET_KEY", "change-this-before-data-collection")
MAX_COMMENT_LENGTH = 1000
MAX_FACTOR_EVIDENCE_LENGTH = 1000
RUBRIC_VERSION = "qi_lan_v2_2026-10-13"
REQUIRE_EVIDENCE_FOR_SCORED = os.environ.get("HUMAN_EVAL_REQUIRE_EVIDENCE_FOR_SCORED", "0").lower() in {"1", "true", "yes"}
RESEARCHER_USERNAME = os.environ.get("HUMAN_EVAL_ADMIN_USERNAME", "researcher")
# Generate with: python scripts/generate_admin_password_hash.py
RESEARCHER_PASSWORD_HASH = os.environ.get("HUMAN_EVAL_ADMIN_PASSWORD_HASH", "")
