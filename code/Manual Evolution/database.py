import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import config


SQLITE_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS evaluator_profiles (
    evaluator_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    full_name_normalized TEXT NOT NULL UNIQUE,
    education_level TEXT NOT NULL,
    major_field TEXT NOT NULL,
    design_experience TEXT NOT NULL,
    gui_web_experience TEXT NOT NULL,
    software_testing_experience TEXT NOT NULL,
    ai_llm_experience TEXT NOT NULL,
    ui_ux_experience TEXT NOT NULL,
    consent INTEGER NOT NULL CHECK (consent = 1),
    pin_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluation_sessions (
    evaluator_id TEXT NOT NULL,
    session_number INTEGER NOT NULL CHECK (session_number BETWEEN 1 AND 3),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'in_progress', 'completed')),
    locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1)),
    started_at TEXT,
    completed_at TEXT,
    PRIMARY KEY (evaluator_id, session_number)
);
CREATE TABLE IF NOT EXISTS ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluator_id TEXT NOT NULL,
    gui_id TEXT NOT NULL,
    requirement_id INTEGER NOT NULL,
    session_number INTEGER NOT NULL CHECK (session_number BETWEEN 1 AND 3),
    presentation_order INTEGER NOT NULL CHECK (presentation_order BETWEEN 1 AND 15),
    layout_score INTEGER NOT NULL CHECK (layout_score BETWEEN 1 AND 5),
    requirement_coverage_score INTEGER NOT NULL CHECK (requirement_coverage_score BETWEEN 1 AND 5),
    visual_design_score INTEGER NOT NULL CHECK (visual_design_score BETWEEN 1 AND 5),
    functional_representation_score INTEGER NOT NULL CHECK (functional_representation_score BETWEEN 1 AND 5),
    usability_score INTEGER NOT NULL CHECK (usability_score BETWEEN 1 AND 5),
    comment TEXT NOT NULL DEFAULT '' CHECK (length(comment) <= 1000),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    rubric_version TEXT NOT NULL DEFAULT 'legacy_v1',
    UNIQUE (evaluator_id, gui_id)
);
CREATE INDEX IF NOT EXISTS idx_ratings_session
ON ratings(evaluator_id, session_number, presentation_order);
CREATE TABLE IF NOT EXISTS rubric_sessions (
    evaluator_id TEXT NOT NULL,
    session_number INTEGER NOT NULL CHECK (session_number BETWEEN 1 AND 3),
    rubric_version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'in_progress', 'completed')),
    locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1)),
    started_at TEXT,
    completed_at TEXT,
    PRIMARY KEY (evaluator_id, session_number, rubric_version)
);
CREATE TABLE IF NOT EXISTS rating_summaries (
    evaluator_id TEXT NOT NULL,
    gui_id TEXT NOT NULL,
    requirement_id INTEGER NOT NULL,
    session_number INTEGER NOT NULL CHECK (session_number BETWEEN 1 AND 3),
    presentation_order INTEGER NOT NULL CHECK (presentation_order BETWEEN 1 AND 15),
    rubric_version TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '' CHECK (length(comment) <= 1000),
    overall_status TEXT NOT NULL CHECK (overall_status IN ('complete', 'incomplete', 'not_applicable')),
    overall_score REAL,
    provisional_overall_mean REAL,
    status_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (evaluator_id, gui_id, rubric_version),
    CHECK ((overall_status = 'complete' AND overall_score BETWEEN 1 AND 5 AND provisional_overall_mean IS NULL)
        OR (overall_status = 'incomplete' AND overall_score IS NULL)
        OR (overall_status = 'not_applicable' AND overall_score IS NULL AND provisional_overall_mean IS NULL))
);
CREATE TABLE IF NOT EXISTS dimension_results (
    evaluator_id TEXT NOT NULL,
    gui_id TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    dimension_id TEXT NOT NULL,
    dimension_status TEXT NOT NULL CHECK (dimension_status IN ('complete', 'incomplete', 'not_applicable')),
    dimension_score REAL,
    provisional_mean REAL,
    status_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (evaluator_id, gui_id, rubric_version, dimension_id),
    CHECK ((dimension_status = 'complete' AND dimension_score BETWEEN 1 AND 5 AND provisional_mean IS NULL)
        OR (dimension_status = 'incomplete' AND dimension_score IS NULL)
        OR (dimension_status = 'not_applicable' AND dimension_score IS NULL AND provisional_mean IS NULL))
);
CREATE TABLE IF NOT EXISTS factor_ratings (
    evaluator_id TEXT NOT NULL,
    gui_id TEXT NOT NULL,
    requirement_id INTEGER NOT NULL,
    session_number INTEGER NOT NULL CHECK (session_number BETWEEN 1 AND 3),
    presentation_order INTEGER NOT NULL CHECK (presentation_order BETWEEN 1 AND 15),
    rubric_version TEXT NOT NULL,
    dimension_id TEXT NOT NULL,
    factor_id TEXT NOT NULL,
    factor_status TEXT NOT NULL CHECK (factor_status IN ('scored', 'not_applicable', 'cannot_assess')),
    factor_score INTEGER,
    factor_evidence TEXT NOT NULL DEFAULT '' CHECK (length(factor_evidence) <= 1000),
    status_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (evaluator_id, gui_id, rubric_version, dimension_id, factor_id),
    CHECK ((factor_status = 'scored' AND factor_score BETWEEN 1 AND 5 AND status_reason = '')
        OR (factor_status IN ('not_applicable', 'cannot_assess') AND factor_score IS NULL AND length(trim(status_reason)) > 0))
);
CREATE INDEX IF NOT EXISTS idx_summary_session
ON rating_summaries(evaluator_id, rubric_version, session_number, presentation_order);
CREATE INDEX IF NOT EXISTS idx_factor_session
ON factor_ratings(evaluator_id, rubric_version, session_number, presentation_order);
CREATE TABLE IF NOT EXISTS auth_rate_limits (
    scope TEXT NOT NULL,
    identifier_hash TEXT NOT NULL,
    window_started TEXT NOT NULL,
    attempts INTEGER NOT NULL CHECK (attempts >= 0),
    blocked_until TEXT,
    PRIMARY KEY (scope, identifier_hash)
);
"""


POSTGRES_SCHEMA = SQLITE_SCHEMA.replace("PRAGMA foreign_keys = ON;", "").replace(
    "id INTEGER PRIMARY KEY AUTOINCREMENT", "id BIGSERIAL PRIMARY KEY"
).replace(" REAL", " DOUBLE PRECISION")


class DatabaseConnection:
    def __init__(self, connection, backend):
        self._connection = connection
        self.backend = backend

    def execute(self, sql, parameters=()):
        if self.backend == "postgresql":
            sql = sql.replace("?", "%s")
        return self._connection.execute(sql, parameters)

    def executemany(self, sql, parameters):
        if self.backend == "postgresql":
            sql = sql.replace("?", "%s")
            with self._connection.cursor() as cursor:
                cursor.executemany(sql, parameters)
            return None
        return self._connection.executemany(sql, parameters)

    def executescript(self, sql):
        if self.backend != "sqlite":
            raise RuntimeError("executescript is only available for SQLite")
        return self._connection.executescript(sql)

    def commit(self):
        return self._connection.commit()

    def rollback(self):
        return self._connection.rollback()

    def close(self):
        return self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type:
            self.rollback()
        else:
            self.commit()
        self.close()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def database_backend():
    return "postgresql" if config.DATABASE_URL else "sqlite"


def _postgres_url():
    if config.DATABASE_URL.startswith("postgres://"):
        return "postgresql://" + config.DATABASE_URL.removeprefix("postgres://")
    return config.DATABASE_URL


def connect():
    if database_backend() == "postgresql":
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as error:
            raise RuntimeError("PostgreSQL mode requires psycopg; install project requirements") from error
        connection = psycopg.connect(_postgres_url(), row_factory=dict_row)
        return DatabaseConnection(connection, "postgresql")
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return DatabaseConnection(connection, "sqlite")


@contextmanager
def transaction(immediate=False):
    connection = connect()
    try:
        if immediate:
            if connection.backend == "sqlite":
                connection.execute("BEGIN IMMEDIATE")
            else:
                connection.execute("SELECT pg_advisory_xact_lock(731104)")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _postgres_statements():
    return [statement.strip() for statement in POSTGRES_SCHEMA.split(";") if statement.strip()]


def _seed_sessions(connection):
    pending_sessions = [
        (evaluator, session_number)
        for evaluator in config.EVALUATORS for session_number in range(1, 4)
    ]
    rubric_sessions = [
        (evaluator, session_number, config.RUBRIC_VERSION)
        for evaluator in config.EVALUATORS for session_number in range(1, 4)
    ]
    if connection.backend == "postgresql":
        connection.executemany(
            """INSERT INTO evaluation_sessions (evaluator_id, session_number)
               VALUES (?, ?) ON CONFLICT (evaluator_id, session_number) DO NOTHING""",
            pending_sessions,
        )
        connection.executemany(
            """INSERT INTO rubric_sessions (evaluator_id, session_number, rubric_version)
               VALUES (?, ?, ?) ON CONFLICT (evaluator_id, session_number, rubric_version) DO NOTHING""",
            rubric_sessions,
        )
    else:
        connection.executemany(
            "INSERT OR IGNORE INTO evaluation_sessions (evaluator_id, session_number) VALUES (?, ?)",
            pending_sessions,
        )
        connection.executemany(
            "INSERT OR IGNORE INTO rubric_sessions (evaluator_id, session_number, rubric_version) VALUES (?, ?, ?)",
            rubric_sessions,
        )


def initialize_database():
    with transaction(immediate=True) as connection:
        if connection.backend == "postgresql":
            for statement in _postgres_statements():
                connection.execute(statement)
        else:
            connection.executescript(SQLITE_SCHEMA)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(evaluator_profiles)")}
            if "full_name_normalized" not in columns:
                connection.execute("ALTER TABLE evaluator_profiles ADD COLUMN full_name_normalized TEXT")
                connection.execute("UPDATE evaluator_profiles SET full_name_normalized=lower(trim(full_name))")
            if "design_experience" not in columns:
                connection.execute("ALTER TABLE evaluator_profiles ADD COLUMN design_experience TEXT")
                connection.execute("UPDATE evaluator_profiles SET design_experience=gui_web_experience")
            rating_columns = {row["name"] for row in connection.execute("PRAGMA table_info(ratings)")}
            if "rubric_version" not in rating_columns:
                connection.execute("ALTER TABLE ratings ADD COLUMN rubric_version TEXT NOT NULL DEFAULT 'legacy_v1'")
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_profiles_name_normalized "
            "ON evaluator_profiles(full_name_normalized)"
        )
        _seed_sessions(connection)


def require_database_initialized():
    try:
        connection = connect()
        try:
            connection.execute("SELECT 1 FROM evaluator_profiles LIMIT 1")
            connection.execute("SELECT 1 FROM rubric_sessions LIMIT 1")
        finally:
            connection.close()
    except Exception as error:
        raise RuntimeError(
            "Database is not initialized. Run scripts/init_database.py before starting the application."
        ) from error
