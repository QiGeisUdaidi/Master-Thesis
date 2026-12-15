import os
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash


TEST_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

config.DATABASE_PATH = TEST_ROOT / "human_evaluation_test.db"
config.EXPORTS_DIR = TEST_ROOT / "exports"
config.RESEARCHER_USERNAME = "test-researcher"
config.ADMIN_HASH = generate_password_hash("TestAdmin!2026")
config.SECRET_KEY = "isolated-test-environment-only"

if not config.DATABASE_PATH.exists():
    raise SystemExit(
        f"Missing isolated test database: {config.DATABASE_PATH}\n"
        "Run: python test_environment\\generate_test_data.py --force"
    )

from app import create_app


app = create_app({
    "SECRET_KEY": config.SECRET_KEY,
    "RESEARCHER_USERNAME": config.RESEARCHER_USERNAME,
    "RESEARCHER_PASSWORD_HASH": config.ADMIN_HASH,
})


if __name__ == "__main__":
    port = int(os.environ.get("HUMAN_EVAL_TEST_PORT", "5058"))
    print(f"TEST-ONLY server using {config.DATABASE_PATH}")
    print(f"Open http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
