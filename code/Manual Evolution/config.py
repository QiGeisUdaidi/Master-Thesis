import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "deployment_assets"
REQUIREMENTS_DIR = Path(os.environ.get(
    "HUMAN_EVAL_REQUIREMENTS_DIR", ASSETS_DIR / "requirements"
))
SCREENSHOTS_DIR = Path(os.environ.get(
    "HUMAN_EVAL_SOURCE_SCREENSHOTS_DIR", BASE_DIR / "source_screenshots"
))
DATA_DIR = BASE_DIR / "experiment_data"
EXPORTS_DIR = BASE_DIR / "exports"
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
DATABASE_PATH = Path(os.environ.get("HUMAN_EVAL_SQLITE_PATH", BASE_DIR / "human_evaluation.db"))
MAPPING_FILENAME = os.environ.get("HUMAN_EVAL_MAPPING_FILE", "gui_mapping.csv")
RUBRIC_PATH = Path(os.environ.get("HUMAN_EVAL_RUBRIC_PATH", BASE_DIR / "rubrics" / "qi_lan_v2.json"))

RANDOM_SEED = 42
REQUIREMENT_COUNT = 15
EVALUATORS = [f"E{i:03d}" for i in range(1, 11)]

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
COMMENT_LIMIT = 1000
EVIDENCE_LIMIT = 1000
RUBRIC_VERSION = "qi_lan_v2_2026-10-13"
REQUIRE_EVIDENCE = os.environ.get("HUMAN_EVAL_REQUIRE_EVIDENCE_FOR_SCORED", "0").lower() in {"1", "true", "yes"}
RESEARCHER_USERNAME = os.environ.get("HUMAN_EVAL_ADMIN_USERNAME", "researcher")
ADMIN_HASH = os.environ.get("HUMAN_EVAL_ADMIN_PASSWORD_HASH", "")
PRODUCTION_MODE = os.environ.get("HUMAN_EVAL_ENV", "development").lower() == "production" or bool(os.environ.get("VERCEL"))
LOGIN_ATTEMPTS = int(os.environ.get("HUMAN_EVAL_LOGIN_MAX_ATTEMPTS", "5"))
WINDOW_SECONDS = int(os.environ.get("HUMAN_EVAL_LOGIN_WINDOW_SECONDS", "900"))
BLOCK_SECONDS = int(os.environ.get("HUMAN_EVAL_LOGIN_BLOCK_SECONDS", "900"))
