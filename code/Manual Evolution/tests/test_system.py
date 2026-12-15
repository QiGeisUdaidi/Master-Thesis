import csv
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

import config
from app import create_app
from database import DatabaseConnection, connect, initialize_database
from experiment import file_sha256, load_experiment, validate_loaded_experiment
from rubric import RubricValidationError, load_rubric, validate_and_calculate_submission
from scripts.export_results import main as export_results
from scripts.prepare_experiment import generate


PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c63606060f80f0001040100b51c0c020000000049454e44ae426082")


class DatabaseConnectionTest(unittest.TestCase):
    def test_postgresql_executemany_uses_cursor_and_converts_placeholders(self):
        calls = []

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                calls.append(("cursor_closed",))

            def executemany(self, sql, parameters):
                calls.append(("executemany", sql, parameters))

        class FakeConnection:
            def cursor(self):
                calls.append(("cursor_opened",))
                return FakeCursor()

        connection = DatabaseConnection(FakeConnection(), "postgresql")
        parameters = [("E001", 1), ("E001", 2)]
        self.assertIsNone(connection.executemany(
            "INSERT INTO sessions (evaluator_id, session_number) VALUES (?, ?)",
            parameters,
        ))
        self.assertEqual([
            ("cursor_opened",),
            ("executemany", "INSERT INTO sessions (evaluator_id, session_number) VALUES (%s, %s)", parameters),
            ("cursor_closed",),
        ], calls)


class SystemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.originals = {key: getattr(config, key) for key in (
            "REQUIREMENTS_DIR", "SCREENSHOTS_DIR", "DATA_DIR", "DATABASE_PATH", "EXPORTS_DIR",
        )}
        config.REQUIREMENTS_DIR = cls.root / "requirements"
        config.SCREENSHOTS_DIR = cls.root / "screenshots"
        config.DATA_DIR = cls.root / "experiment_data"
        config.DATABASE_PATH = cls.root / "test.db"
        config.EXPORTS_DIR = cls.root / "exports"
        config.REQUIREMENTS_DIR.mkdir()
        for requirement_id in range(1, 51):
            (config.REQUIREMENTS_DIR / f"{requirement_id}.txt").write_text(
                f"Requirement {requirement_id}\nBuild a clear interface with a visible action.", encoding="utf-8"
            )
        for folder in config.SELECTED_MODELS.values():
            model_dir = config.SCREENSHOTS_DIR / folder
            model_dir.mkdir(parents=True)
            for requirement_id in range(1, 51):
                (model_dir / f"{requirement_id}.png").write_bytes(PNG)
        selected, mapping, assignments = generate()
        config.DATA_DIR.mkdir()
        (config.DATA_DIR / "selected_requirements.json").write_text(json.dumps(selected), encoding="utf-8")
        with (config.DATA_DIR / "gui_mapping.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=mapping[0].keys()); writer.writeheader(); writer.writerows(mapping)
        with (config.DATA_DIR / "assignments.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=assignments[0].keys()); writer.writeheader(); writer.writerows(assignments)
        metadata = {"random_seed": 42, "assignment_sha256": file_sha256(config.DATA_DIR / "assignments.csv")}
        (config.DATA_DIR / "experiment_config.json").write_text(json.dumps(metadata), encoding="utf-8")
        cls.rubric = load_rubric()
        initialize_database()
        cls.app = create_app({
            "TESTING": True, "SECRET_KEY": "test-secret",
            "EXPERIMENT_DATA_DIR": config.DATA_DIR,
            "RESEARCHER_USERNAME": "lab-admin",
            "RESEARCHER_PASSWORD_HASH": generate_password_hash("admin-password"),
        })

    @classmethod
    def tearDownClass(cls):
        for key, value in cls.originals.items():
            setattr(config, key, value)
        cls.temp.cleanup()

    def setUp(self):
        with closing(connect()) as connection:
            for table in ("auth_rate_limits", "factor_ratings", "dimension_results", "rating_summaries", "ratings", "evaluator_profiles"):
                connection.execute(f"DELETE FROM {table}")
            connection.execute("UPDATE rubric_sessions SET status='pending', locked=0, started_at=NULL, completed_at=NULL")
            connection.execute("UPDATE evaluation_sessions SET status='pending', locked=0, started_at=NULL, completed_at=NULL")
            connection.commit()
        self.client = self.app.test_client()

    def csrf(self, client=None):
        with (client or self.client).session_transaction() as session:
            return session["csrf_token"]

    def register(self, client=None, name="Test Person", pin="1234"):
        client = client or self.client
        client.get("/")
        return client.post("/register", data={
            "csrf_token": self.csrf(client), "full_name": name,
            "education_level": "Master's", "major_field": "Computer Science",
            "design_experience": "1–3 years", "pin": pin, "consent": "yes",
        })

    def payload(self, client=None, score=4):
        with (client or self.client).session_transaction() as session:
            token = session.get("csrf_token", "")
        data = {"csrf_token": token, "comment": "Saved whole-page comment"}
        for dimension in self.rubric["dimensions"]:
            for factor in dimension["factors"]:
                data[f"{factor['id']}_choice"] = f"score_{score}"
                data[f"{factor['id']}_evidence"] = f"Evidence for {factor['id']}"
                data[f"{factor['id']}_reason"] = ""
        return data

    def score(self, session_number, position, data=None, client=None):
        client = client or self.client
        return client.post(f"/evaluate/{session_number}/{position}", data=data or self.payload(client))

    def test_rubric_matches_word_structure_and_factor_specific_anchors(self):
        self.assertEqual([5, 3, 4, 4, 4], [len(item["factors"]) for item in self.rubric["dimensions"]])
        self.assertEqual(20, sum(len(item["factors"]) for item in self.rubric["dimensions"]))
        self.assertEqual("Content Fidelity", self.rubric["dimensions"][1]["name"])
        self.assertEqual("Absence of materially unsupported additions", self.rubric["dimensions"][1]["factors"][2]["name"])
        self.assertEqual("The factor largely fails; its core quality is not established.", self.rubric["general_scale"][0]["boundary"])
        self.assertEqual(
            "Components of the same type widely use conflicting styles, with no unified convention.",
            self.rubric["dimensions"][2]["factors"][3]["rubric"]["1"],
        )
        self.assertEqual([], validate_loaded_experiment(load_experiment()))

    def test_gui_mapping_duplicate_is_rejected_explicitly(self):
        bad_dir = self.root / "bad_mapping"
        shutil.copytree(config.DATA_DIR, bad_dir)
        mapping_path = bad_dir / "gui_mapping.csv"
        with mapping_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows.append(dict(rows[0]))
        with mapping_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        with self.assertRaisesRegex(RuntimeError, "duplicate GUI IDs"):
            load_experiment(bad_dir)

    def test_calculation_special_cases_and_validation(self):
        data = self.payload()
        for index, score in enumerate((1, 2, 3, 4, 5), start=1):
            data[f"D1_F{index}_choice"] = f"score_{score}"
        data["D2_F2_choice"] = "cannot_assess"; data["D2_F2_reason"] = "No verifiable information is visible."
        data["D3_F4_choice"] = "not_applicable"; data["D3_F4_reason"] = "No comparable repeated components are visible."
        data["D4_dimension_status"] = "not_applicable"; data["D4_dimension_reason"] = "The requirement specifies no user action."
        factors, dimensions, overall = validate_and_calculate_submission(data, self.rubric)
        results = {item["dimension_id"]: item for item in dimensions}
        self.assertEqual(3.0, results["D1"]["dimension_score"])
        self.assertEqual("incomplete", results["D2"]["dimension_status"])
        self.assertIsNone(results["D2"]["dimension_score"])
        self.assertEqual(4.0, results["D2"]["provisional_mean"])
        self.assertEqual(4.0, results["D3"]["dimension_score"])
        self.assertEqual("not_applicable", results["D4"]["dimension_status"])
        self.assertEqual("incomplete", overall["overall_status"])
        self.assertIsNone(overall["overall_score"])
        self.assertIsNotNone(overall["provisional_overall_mean"])
        self.assertTrue(all(row["factor_score"] is None for row in factors if row["dimension_id"] == "D4"))

        missing_reason = self.payload(); missing_reason["D2_F2_choice"] = "cannot_assess"
        with self.assertRaises(RubricValidationError):
            validate_and_calculate_submission(missing_reason, self.rubric)
        illegal_na = self.payload(); illegal_na["D1_F1_choice"] = "not_applicable"; illegal_na["D1_F1_reason"] = "Not allowed"
        with self.assertRaises(RubricValidationError):
            validate_and_calculate_submission(illegal_na, self.rubric)
        missing = self.payload(); del missing["D5_F4_choice"]
        with self.assertRaises(RubricValidationError):
            validate_and_calculate_submission(missing, self.rubric)

    def test_atomic_save_resume_review_lock_and_blinding(self):
        self.assertEqual(302, self.register().status_code)
        page = self.client.get("/evaluate/1/1")
        self.assertIn(b"Factor ratings", page.data)
        self.assertNotIn(config.RUBRIC_VERSION.encode(), page.data)
        self.assertEqual(20, page.data.count(b"data-factor="))
        for private_value in ("model_name", "model_folder", "screenshot_file", "qwen", "llama", ".png"):
            self.assertNotIn(private_value.encode(), page.data.lower())
        invalid = self.payload(); invalid["D2_F2_choice"] = "cannot_assess"; invalid["D2_F2_reason"] = ""
        self.assertEqual(400, self.score(1, 1, invalid).status_code)
        with closing(connect()) as connection:
            self.assertEqual(0, connection.execute("SELECT COUNT(*) FROM factor_ratings").fetchone()[0])
        payload = self.payload(); payload["D3_F4_choice"] = "not_applicable"; payload["D3_F4_reason"] = "No comparable repeated components."
        self.assertEqual(302, self.score(1, 1, payload).status_code)
        refreshed = self.client.get("/evaluate/1/1")
        self.assertIn(b"Evidence for D1_F1", refreshed.data)
        self.assertIn(b'value="not_applicable" checked', refreshed.data)
        self.assertIn("/evaluate/1/2", self.client.get("/resume").location)
        with closing(connect()) as connection:
            self.assertEqual(20, connection.execute("SELECT COUNT(*) FROM factor_ratings").fetchone()[0])
            self.assertEqual(5, connection.execute("SELECT COUNT(*) FROM dimension_results").fetchone()[0])
        for position in range(2, 16):
            self.assertEqual(302, self.score(1, position).status_code)
        review = self.client.get("/review/1")
        self.assertIn(b"15 / 15 completed", review.data)
        self.assertIn(b"D1", review.data)
        self.assertEqual(302, self.client.post("/complete-session/1", data={"csrf_token": self.csrf(), "confirm": "yes"}).status_code)
        self.assertEqual(403, self.score(1, 1).status_code)
        self.assertEqual(403, self.client.get("/evaluate/3/1").status_code)
        self.score(2, 1); self.score(2, 2)
        self.client.post("/logout", data={"csrf_token": self.csrf()})
        self.client.get("/")
        self.client.post("/login", data={"csrf_token": self.csrf(), "full_name": " TEST PERSON ", "pin": "1234"})
        self.assertIn("/evaluate/2/3", self.client.get("/resume").location)

    def test_d4_all_controls_missing_is_incomplete_without_fake_scores(self):
        data = self.payload()
        for factor_id in ("D4_F1", "D4_F2", "D4_F3"):
            data[f"{factor_id}_choice"] = "cannot_assess"
            data[f"{factor_id}_reason"] = "All corresponding controls are absent."
        data["D4_F4_choice"] = "score_1"
        _, dimensions, _ = validate_and_calculate_submission(data, self.rubric)
        d4 = next(item for item in dimensions if item["dimension_id"] == "D4")
        self.assertEqual("incomplete", d4["dimension_status"])
        self.assertIsNone(d4["dimension_score"])
        self.assertEqual(1.0, d4["provisional_mean"])

    def test_researcher_exports_wide_factor_long_and_anonymous_profiles(self):
        self.register(); self.score(1, 1)
        researcher = self.app.test_client(); researcher.get("/researcher/login")
        self.assertEqual(401, researcher.post("/researcher/login", data={"csrf_token": self.csrf(researcher), "username": "lab-admin", "password": "1234"}).status_code)
        researcher.get("/researcher/login")
        self.assertEqual(302, researcher.post("/researcher/login", data={"csrf_token": self.csrf(researcher), "username": "lab-admin", "password": "admin-password"}).status_code)
        wide = researcher.get("/researcher/export/ratings.csv")
        factors = researcher.get("/researcher/export/factors.csv")
        profiles = researcher.get("/researcher/export/profiles.csv")
        self.assertEqual(200, wide.status_code); self.assertEqual(200, factors.status_code)
        wide_rows = list(csv.DictReader(wide.data.decode("utf-8-sig").splitlines()))
        factor_rows = list(csv.DictReader(factors.data.decode("utf-8-sig").splitlines()))
        self.assertEqual(1, len(wide_rows)); self.assertEqual(20, len(factor_rows))
        self.assertEqual(config.RUBRIC_VERSION, wide_rows[0]["rubric_version"])
        self.assertTrue(wide_rows[0]["model_name"]); self.assertTrue(wide_rows[0]["screenshot_file"])
        self.assertEqual("D1_F1", factor_rows[0]["factor_id"])
        self.assertNotIn("full_name", profiles.data.decode("utf-8-sig").splitlines()[0])
        export_results()
        self.assertTrue((config.EXPORTS_DIR / "human_evaluation_factor_ratings.csv").is_file())

    def test_migration_preserves_legacy_v1_without_conversion(self):
        migration_db = self.root / "legacy_migration.db"
        connection = sqlite3.connect(migration_db)
        connection.executescript("""
        CREATE TABLE ratings (
          id INTEGER PRIMARY KEY AUTOINCREMENT, evaluator_id TEXT NOT NULL, gui_id TEXT NOT NULL,
          requirement_id INTEGER NOT NULL, session_number INTEGER NOT NULL, presentation_order INTEGER NOT NULL,
          layout_score INTEGER NOT NULL, requirement_coverage_score INTEGER NOT NULL,
          visual_design_score INTEGER NOT NULL, functional_representation_score INTEGER NOT NULL,
          usability_score INTEGER NOT NULL, comment TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          UNIQUE(evaluator_id, gui_id));
        INSERT INTO ratings VALUES (1,'E001','GUI_001',2,1,1,4,3,5,2,4,'legacy','old','old');
        """)
        connection.close()
        original = config.DATABASE_PATH
        try:
            config.DATABASE_PATH = migration_db
            initialize_database()
            connection = sqlite3.connect(migration_db)
            self.assertEqual((1, "legacy_v1"), connection.execute("SELECT COUNT(*), rubric_version FROM ratings").fetchone())
            self.assertEqual(0, connection.execute("SELECT COUNT(*) FROM factor_ratings").fetchone()[0])
            connection.close()
        finally:
            config.DATABASE_PATH = original

    def test_pin_hash_and_duplicate_name_are_preserved(self):
        self.register()
        with closing(connect()) as connection:
            profile = connection.execute("SELECT evaluator_id, pin_hash FROM evaluator_profiles").fetchone()
        self.assertEqual("E001", profile["evaluator_id"])
        self.assertNotEqual("1234", profile["pin_hash"])
        self.assertTrue(check_password_hash(profile["pin_hash"], "1234"))
        other = self.app.test_client(); other.get("/")
        duplicate = self.register(other, " test   PERSON ", "9999")
        self.assertEqual(409, duplicate.status_code)

    def test_evaluator_login_is_rate_limited_without_storing_identity(self):
        self.assertEqual(302, self.register(name="Rate Limit Person", pin="2468").status_code)
        client = self.app.test_client()
        client.get("/")
        for _ in range(config.LOGIN_ATTEMPTS):
            response = client.post("/login", data={
                "csrf_token": self.csrf(client), "full_name": "Rate Limit Person", "pin": "0000",
            })
            self.assertEqual(401, response.status_code)
        blocked = client.post("/login", data={
            "csrf_token": self.csrf(client), "full_name": "Rate Limit Person", "pin": "2468",
        })
        self.assertEqual(429, blocked.status_code)
        with closing(connect()) as connection:
            row = connection.execute("SELECT * FROM auth_rate_limits").fetchone()
        self.assertIsNotNone(row)
        self.assertNotIn("Rate Limit Person", str(dict(row)))

    def test_production_refuses_sqlite_and_missing_secrets(self):
        original = config.PRODUCTION_MODE
        try:
            config.PRODUCTION_MODE = True
            with self.assertRaisesRegex(RuntimeError, "Production requires DATABASE_URL"):
                create_app({"SKIP_FILE_VALIDATION": True})
        finally:
            config.PRODUCTION_MODE = original


if __name__ == "__main__":
    unittest.main()
