import csv
import hmac
import io
import os
import secrets
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from flask import Flask, abort, flash, make_response, redirect, render_template, request, send_file, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import config
from database import connect, require_database_initialized, transaction, utc_now
from experiment import load_experiment, validate_loaded_experiment
from research_exports import FACTOR_FIELDS, build_factor_rows, build_wide_rows, wide_fields
from rubric import RubricValidationError, display_number, load_rubric, validate_and_calculate_submission

PROFILE_FIELDS = (
    "full_name", "education_level", "major_field", "design_experience",
)


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("HUMAN_EVAL_SECRET_KEY", config.SECRET_KEY),
        RESEARCHER_USERNAME=config.RESEARCHER_USERNAME,
        RESEARCHER_PASSWORD_HASH=config.ADMIN_HASH,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=config.PRODUCTION_MODE,
    )
    if test_config:
        app.config.update(test_config)
    if config.PRODUCTION_MODE and not app.config.get("TESTING"):
        if not config.DATABASE_URL:
            raise RuntimeError("Production requires DATABASE_URL; SQLite is local-development only.")
        if app.config["SECRET_KEY"] == "change-this-before-data-collection":
            raise RuntimeError("Production requires a unique HUMAN_EVAL_SECRET_KEY.")
        if not app.config["RESEARCHER_PASSWORD_HASH"]:
            raise RuntimeError("Production requires HUMAN_EVAL_ADMIN_PASSWORD_HASH.")

    data_dir = app.config.get("EXPERIMENT_DATA_DIR", config.DATA_DIR)
    experiment = load_experiment(data_dir)
    rubric = load_rubric(app.config.get("RUBRIC_PATH", config.RUBRIC_PATH))
    if not app.config.get("SKIP_FILE_VALIDATION", False):
        errors = validate_loaded_experiment(experiment)
        if errors:
            raise RuntimeError("Experiment validation failed; refusing to start:\n" + "\n".join(errors))
    app.extensions["experiment"] = experiment
    app.extensions["rubric"] = rubric
    require_database_initialized()

    @app.context_processor
    def template_globals():
        return {"csrf_token": ensure_csrf_token()}

    def ensure_csrf_token():
        session.setdefault("csrf_token", secrets.token_urlsafe(24))
        return session["csrf_token"]

    def verify_csrf():
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not supplied or not hmac.compare_digest(supplied, session.get("csrf_token", "")):
            abort(400, "Invalid CSRF token")

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if session.get("evaluator_id") not in config.EVALUATORS:
                return redirect(url_for("index"))
            return view(*args, **kwargs)
        return wrapped

    def researcher_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not session.get("researcher_authenticated"):
                return redirect(url_for("researcher_login"))
            return view(*args, **kwargs)
        return wrapped

    def normalize_name(value):
        return " ".join(value.split()).casefold()

    def login_identifier(scope, identity):
        remote_address = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",", 1)[0].strip()
        value = f"{scope}\0{normalize_name(identity)}\0{remote_address}".encode("utf-8")
        return hmac.new(app.config["SECRET_KEY"].encode("utf-8"), value, "sha256").hexdigest()

    def login_is_blocked(scope, identifier_hash):
        with closing(connect()) as connection:
            row = connection.execute(
                "SELECT blocked_until FROM auth_rate_limits WHERE scope=? AND identifier_hash=?",
                (scope, identifier_hash),
            ).fetchone()
        return bool(row and row["blocked_until"] and datetime.fromisoformat(row["blocked_until"]) > datetime.now(timezone.utc))

    def record_login_failure(scope, identifier_hash):
        now = datetime.now(timezone.utc)
        with transaction(immediate=True) as connection:
            row = connection.execute(
                "SELECT * FROM auth_rate_limits WHERE scope=? AND identifier_hash=?",
                (scope, identifier_hash),
            ).fetchone()
            window_started = datetime.fromisoformat(row["window_started"]) if row else now
            attempts = int(row["attempts"]) if row else 0
            if now - window_started >= timedelta(seconds=config.WINDOW_SECONDS):
                window_started, attempts = now, 0
            attempts += 1
            blocked_until = None
            if attempts >= config.LOGIN_ATTEMPTS:
                blocked_until = (now + timedelta(seconds=config.BLOCK_SECONDS)).isoformat(timespec="seconds")
            connection.execute(
                """INSERT INTO auth_rate_limits
                   (scope, identifier_hash, window_started, attempts, blocked_until)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(scope, identifier_hash) DO UPDATE SET
                     window_started=excluded.window_started, attempts=excluded.attempts,
                     blocked_until=excluded.blocked_until""",
                (scope, identifier_hash, window_started.isoformat(timespec="seconds"), attempts, blocked_until),
            )

    def clear_login_failures(scope, identifier_hash):
        with transaction(immediate=True) as connection:
            connection.execute(
                "DELETE FROM auth_rate_limits WHERE scope=? AND identifier_hash=?",
                (scope, identifier_hash),
            )

    def next_evaluator_id(connection):
        used = {row["evaluator_id"] for row in connection.execute("SELECT evaluator_id FROM evaluator_profiles")}
        return next((evaluator_id for evaluator_id in config.EVALUATORS if evaluator_id not in used), None)

    def current_session_number(evaluator_id, connection):
        rows = connection.execute(
            "SELECT session_number, status FROM rubric_sessions WHERE evaluator_id=? AND rubric_version=? ORDER BY session_number",
            (evaluator_id, config.RUBRIC_VERSION),
        ).fetchall()
        for row in rows:
            if row["status"] != "completed":
                return row["session_number"]
        return None

    def session_assignment(evaluator_id, session_number):
        return [row for row in experiment["assignments"][evaluator_id] if row["session_number"] == session_number]

    def enforce_current_session(evaluator_id, session_number, connection):
        current = current_session_number(evaluator_id, connection)
        if current is None or session_number != current:
            abort(403, "Only the current unlocked session may be accessed")
        state = connection.execute(
            "SELECT * FROM rubric_sessions WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
            (evaluator_id, session_number, config.RUBRIC_VERSION),
        ).fetchone()
        if state["locked"]:
            abort(403, "This session is locked")
        return state

    @app.get("/")
    def index():
        if session.get("evaluator_id"):
            return redirect(url_for("resume"))
        return render_template("index.html")

    @app.post("/register")
    def register():
        verify_csrf()
        values = {field: request.form.get(field, "").strip() for field in PROFILE_FIELDS}
        pin = request.form.get("pin", "")
        consent = request.form.get("consent") == "yes"
        errors = []
        if any(not value for value in values.values()):
            errors.append("All evaluator information fields are required.")
        if not pin.isdigit() or len(pin) != 4:
            errors.append("PIN must be exactly four digits.")
        if not consent:
            errors.append("Consent is required before evaluation.")
        if errors:
            for error in errors:
                flash(error, "error")
            return render_template("index.html", form=values), 400
        now = utc_now()
        with transaction(immediate=True) as connection:
            normalized_name = normalize_name(values["full_name"])
            if connection.execute("SELECT 1 FROM evaluator_profiles WHERE full_name_normalized=?", (normalized_name,)).fetchone():
                flash("This name may already be registered. Please use Returning Evaluator to resume.", "error")
                return render_template("index.html", login_open=True, login_name=values["full_name"]), 409
            evaluator_id = next_evaluator_id(connection)
            if evaluator_id is None:
                abort(409, "All evaluator places have already been registered")
            connection.execute(
                """INSERT INTO evaluator_profiles
                (evaluator_id, full_name, full_name_normalized, education_level, major_field, design_experience, gui_web_experience,
                 software_testing_experience, ai_llm_experience, ui_ux_experience, consent,
                 pin_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
                (evaluator_id, values["full_name"], normalized_name, values["education_level"], values["major_field"],
                 values["design_experience"], values["design_experience"], values["design_experience"],
                 values["design_experience"], values["design_experience"], generate_password_hash(pin), now, now),
            )
        session.clear(); session["evaluator_id"] = evaluator_id; ensure_csrf_token()
        return redirect(url_for("instructions"))

    @app.post("/login")
    def login():
        verify_csrf()
        full_name = request.form.get("full_name", "").strip()
        pin = request.form.get("pin", "")
        identifier_hash = login_identifier("evaluator", full_name)
        if login_is_blocked("evaluator", identifier_hash):
            abort(429, "Too many login attempts. Please wait before trying again.")
        with closing(connect()) as connection:
            profile = connection.execute("SELECT evaluator_id, pin_hash FROM evaluator_profiles WHERE full_name_normalized=?", (normalize_name(full_name),)).fetchone()
        if not profile or not check_password_hash(profile["pin_hash"], pin):
            record_login_failure("evaluator", identifier_hash)
            flash("Full Name or PIN is incorrect.", "error")
            return render_template("index.html", login_open=True, login_name=full_name), 401
        clear_login_failures("evaluator", identifier_hash)
        evaluator_id = profile["evaluator_id"]
        session.clear(); session["evaluator_id"] = evaluator_id; ensure_csrf_token()
        return redirect(url_for("resume"))

    @app.post("/logout")
    def logout():
        verify_csrf(); session.clear()
        return redirect(url_for("index"))

    @app.get("/instructions")
    @login_required
    def instructions():
        return render_template("instructions.html", evaluator_id=session["evaluator_id"])

    @app.get("/resume")
    @login_required
    def resume():
        evaluator_id = session["evaluator_id"]
        with closing(connect()) as connection:
            current = current_session_number(evaluator_id, connection)
            if current is None:
                return render_template("complete.html", evaluator_id=evaluator_id)
            assignments = session_assignment(evaluator_id, current)
            rated = {row["gui_id"] for row in connection.execute(
                "SELECT gui_id FROM rating_summaries WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
                (evaluator_id, current, config.RUBRIC_VERSION),
            )}
            if len(rated) == 15:
                return redirect(url_for("review", session_number=current))
            next_row = next(row for row in assignments if row["gui_id"] not in rated)
        return redirect(url_for("evaluate", session_number=current, position=next_row["presentation_order"]))

    @app.get("/evaluate/<int:session_number>/<int:position>")
    @login_required
    def evaluate(session_number, position):
        if position not in range(1, 16):
            abort(404)
        evaluator_id = session["evaluator_id"]
        with transaction(immediate=True) as connection:
            state = enforce_current_session(evaluator_id, session_number, connection)
            if state["status"] == "pending":
                connection.execute(
                    "UPDATE rubric_sessions SET status='in_progress', started_at=? WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
                    (utc_now(), evaluator_id, session_number, config.RUBRIC_VERSION),
                )
            assignment = next((row for row in session_assignment(evaluator_id, session_number) if row["presentation_order"] == position), None)
            if not assignment:
                abort(404)
            summary = connection.execute(
                "SELECT * FROM rating_summaries WHERE evaluator_id=? AND gui_id=? AND rubric_version=?",
                (evaluator_id, assignment["gui_id"], config.RUBRIC_VERSION),
            ).fetchone()
            factor_ratings = {
                row["factor_id"]: dict(row) for row in connection.execute(
                    "SELECT * FROM factor_ratings WHERE evaluator_id=? AND gui_id=? AND rubric_version=?",
                    (evaluator_id, assignment["gui_id"], config.RUBRIC_VERSION),
                )
            }
            dimension_results = {
                row["dimension_id"]: dict(row) for row in connection.execute(
                    "SELECT * FROM dimension_results WHERE evaluator_id=? AND gui_id=? AND rubric_version=?",
                    (evaluator_id, assignment["gui_id"], config.RUBRIC_VERSION),
                )
            }
        mapped = experiment["mapping"][assignment["gui_id"]]
        requirement = Path(mapped["requirement_path"]).read_text(encoding="utf-8-sig")
        return render_template("evaluate.html", evaluator_id=evaluator_id, assignment=assignment,
                               requirement=requirement, summary=summary, rubric=rubric,
                               factor_ratings=factor_ratings, dimension_results=dimension_results,
                               require_evidence=config.REQUIRE_EVIDENCE,
                               progress=(position - 1) / 15 * 100, display_number=display_number)

    @app.post("/evaluate/<int:session_number>/<int:position>")
    @login_required
    def save_rating(session_number, position):
        verify_csrf()
        evaluator_id = session["evaluator_id"]
        assignment = next((row for row in session_assignment(evaluator_id, session_number) if row["presentation_order"] == position), None)
        if not assignment:
            abort(404)
        comment = request.form.get("comment", "").strip()
        if len(comment) > config.COMMENT_LIMIT:
            abort(400, "Comment exceeds 1000 characters")
        try:
            factors, dimensions, overall = validate_and_calculate_submission(request.form, rubric)
        except RubricValidationError as error:
            abort(400, str(error))
        now = utc_now()
        with transaction(immediate=True) as connection:
            enforce_current_session(evaluator_id, session_number, connection)
            connection.execute(
                """INSERT INTO rating_summaries
                (evaluator_id, gui_id, requirement_id, session_number, presentation_order,
                 rubric_version, comment, overall_status, overall_score,
                 provisional_overall_mean, status_reason, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(evaluator_id, gui_id, rubric_version) DO UPDATE SET
                  comment=excluded.comment, overall_status=excluded.overall_status,
                  overall_score=excluded.overall_score,
                  provisional_overall_mean=excluded.provisional_overall_mean,
                  status_reason=excluded.status_reason, updated_at=excluded.updated_at""",
                (evaluator_id, assignment["gui_id"], assignment["requirement_id"], session_number,
                 position, config.RUBRIC_VERSION, comment, overall["overall_status"],
                 overall["overall_score"], overall["provisional_overall_mean"],
                 overall["status_reason"], now, now),
            )
            for result in dimensions:
                connection.execute(
                    """INSERT INTO dimension_results
                    (evaluator_id, gui_id, rubric_version, dimension_id, dimension_status,
                     dimension_score, provisional_mean, status_reason, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(evaluator_id, gui_id, rubric_version, dimension_id) DO UPDATE SET
                      dimension_status=excluded.dimension_status,
                      dimension_score=excluded.dimension_score,
                      provisional_mean=excluded.provisional_mean,
                      status_reason=excluded.status_reason, updated_at=excluded.updated_at""",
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(evaluator_id, gui_id, rubric_version, dimension_id, factor_id) DO UPDATE SET
                      factor_status=excluded.factor_status, factor_score=excluded.factor_score,
                      factor_evidence=excluded.factor_evidence,
                      status_reason=excluded.status_reason, updated_at=excluded.updated_at""",
                    (evaluator_id, assignment["gui_id"], assignment["requirement_id"], session_number,
                     position, config.RUBRIC_VERSION, result["dimension_id"], result["factor_id"],
                     result["factor_status"], result["factor_score"], result["factor_evidence"],
                     result["status_reason"], now, now),
                )
        if position == 15:
            return redirect(url_for("review", session_number=session_number))
        return redirect(url_for("evaluate", session_number=session_number, position=position + 1))

    @app.get("/review/<int:session_number>")
    @login_required
    def review(session_number):
        evaluator_id = session["evaluator_id"]
        with closing(connect()) as connection:
            enforce_current_session(evaluator_id, session_number, connection)
            ratings = {row["gui_id"]: dict(row) for row in connection.execute(
                "SELECT * FROM rating_summaries WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
                (evaluator_id, session_number, config.RUBRIC_VERSION),
            )}
            dimensions = {}
            for row in connection.execute(
                "SELECT * FROM dimension_results WHERE evaluator_id=? AND rubric_version=? AND gui_id IN (SELECT gui_id FROM rating_summaries WHERE evaluator_id=? AND session_number=? AND rubric_version=?)",
                (evaluator_id, config.RUBRIC_VERSION, evaluator_id, session_number, config.RUBRIC_VERSION),
            ):
                dimensions.setdefault(row["gui_id"], {})[row["dimension_id"]] = dict(row)
        assignments = session_assignment(evaluator_id, session_number)
        return render_template("review.html", evaluator_id=evaluator_id, session_number=session_number,
                               assignments=assignments, ratings=ratings, dimensions=dimensions,
                               rubric=rubric, display_number=display_number, complete=len(ratings) == 15)

    @app.post("/complete-session/<int:session_number>")
    @login_required
    def complete_session(session_number):
        verify_csrf()
        if request.form.get("confirm") != "yes":
            abort(400, "Explicit confirmation is required")
        evaluator_id = session["evaluator_id"]
        with transaction(immediate=True) as connection:
            enforce_current_session(evaluator_id, session_number, connection)
            count = connection.execute(
                "SELECT COUNT(*) AS rating_count FROM rating_summaries WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
                (evaluator_id, session_number, config.RUBRIC_VERSION),
            ).fetchone()["rating_count"]
            if count != 15:
                abort(400, "All 15 GUIs must be rated before completing the session")
            connection.execute(
                "UPDATE rubric_sessions SET status='completed', locked=1, completed_at=? WHERE evaluator_id=? AND session_number=? AND rubric_version=?",
                (utc_now(), evaluator_id, session_number, config.RUBRIC_VERSION),
            )
        return redirect(url_for("resume"))

    @app.get("/screenshot/<gui_id>")
    @login_required
    def screenshot(gui_id):
        evaluator_id = session["evaluator_id"]
        if gui_id not in {row["gui_id"] for row in experiment["assignments"][evaluator_id]}:
            abort(404)
        mapped = experiment["mapping"].get(gui_id)
        if not mapped:
            abort(404)
        return send_file(mapped["screenshot_path"], mimetype="image/png", conditional=True,
                         download_name=f"{gui_id}.png")

    @app.route("/researcher/login", methods=["GET", "POST"])
    def researcher_login():
        if request.method == "POST":
            verify_csrf()
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            identifier_hash = login_identifier("researcher", username)
            if login_is_blocked("researcher", identifier_hash):
                abort(429, "Too many login attempts. Please wait before trying again.")
            password_hash = app.config["RESEARCHER_PASSWORD_HASH"]
            valid = (
                bool(password_hash)
                and hmac.compare_digest(username, app.config["RESEARCHER_USERNAME"])
                and check_password_hash(password_hash, password)
            )
            if not valid:
                record_login_failure("researcher", identifier_hash)
                flash("Researcher username or password is incorrect, or admin access is not configured.", "error")
                return render_template("researcher_login.html"), 401
            clear_login_failures("researcher", identifier_hash)
            session.clear()
            session["researcher_authenticated"] = True
            ensure_csrf_token()
            return redirect(url_for("researcher_dashboard"))
        return render_template("researcher_login.html")

    @app.post("/researcher/logout")
    @researcher_required
    def researcher_logout():
        verify_csrf()
        session.clear()
        return redirect(url_for("researcher_login"))

    def researcher_data():
        with closing(connect()) as connection:
            profiles = connection.execute(
                """SELECT p.evaluator_id, p.full_name, p.education_level, p.major_field,
                          p.design_experience, p.created_at,
                          (SELECT COUNT(*) FROM rating_summaries r WHERE r.evaluator_id=p.evaluator_id AND r.rubric_version=?) AS rating_count,
                          (SELECT COUNT(*) FROM ratings r WHERE r.evaluator_id=p.evaluator_id) AS legacy_rating_count,
                          (SELECT COUNT(*) FROM rubric_sessions s WHERE s.evaluator_id=p.evaluator_id AND s.rubric_version=? AND s.status='completed') AS completed_sessions
                   FROM evaluator_profiles p ORDER BY p.evaluator_id"""
                , (config.RUBRIC_VERSION, config.RUBRIC_VERSION)
            ).fetchall()
            ratings = connection.execute(
                "SELECT * FROM rating_summaries WHERE rubric_version=? ORDER BY evaluator_id, session_number, presentation_order",
                (config.RUBRIC_VERSION,),
            ).fetchall()
            legacy_count = connection.execute("SELECT COUNT(*) AS rating_count FROM ratings").fetchone()["rating_count"]
        restored = []
        for rating in ratings:
            row = dict(rating)
            row.update({key: experiment["mapping"][rating["gui_id"]][key]
                        for key in ("model_name", "model_folder", "screenshot_file")})
            restored.append(row)
        return profiles, restored, legacy_count

    @app.get("/researcher")
    @researcher_required
    def researcher_dashboard():
        profiles, ratings, legacy_count = researcher_data()
        return render_template("researcher_dashboard.html", profiles=profiles, ratings=ratings,
                               legacy_count=legacy_count, rubric_version=config.RUBRIC_VERSION,
                               display_number=display_number)

    def csv_response(filename, fieldnames, rows):
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        response = make_response("\ufeff" + buffer.getvalue())
        response.headers["Content-Type"] = "text/csv; charset=utf-8"
        response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return response

    @app.get("/researcher/export/ratings.csv")
    @researcher_required
    def researcher_export_ratings():
        with closing(connect()) as connection:
            rows = build_wide_rows(connection, experiment, rubric)
        return csv_response("human_evaluation_all_ratings.csv", wide_fields(rubric), rows)

    @app.get("/researcher/export/factors.csv")
    @researcher_required
    def researcher_export_factors():
        with closing(connect()) as connection:
            rows = build_factor_rows(connection, experiment, rubric)
        return csv_response("human_evaluation_factor_ratings.csv", FACTOR_FIELDS, rows)

    @app.get("/researcher/export/profiles.csv")
    @researcher_required
    def researcher_export_profiles():
        profiles, _, _ = researcher_data()
        fields = ["evaluator_id", "education_level", "major_field", "design_experience", "rating_count", "legacy_rating_count", "completed_sessions", "created_at"]
        return csv_response("evaluator_profiles_anonymized.csv", fields, [dict(row) for row in profiles])

    @app.errorhandler(403)
    def forbidden(error):
        return render_template("error.html", code=403, message=str(error.description)), 403

    @app.errorhandler(400)
    def bad_request(error):
        return render_template("error.html", code=400, message=str(error.description)), 400

    @app.errorhandler(409)
    def conflict(error):
        return render_template("error.html", code=409, message=str(error.description)), 409

    @app.errorhandler(429)
    def too_many_requests(error):
        return render_template("error.html", code=429, message=str(error.description)), 429

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
