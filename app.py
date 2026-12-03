
import os
import json
import sqlite3
import logging
import tempfile
import cv2
import numpy as np

from pathlib import Path
from datetime import datetime, timedelta
from contextlib import contextmanager

from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, jsonify
)
from werkzeug.utils import secure_filename

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEMP_DIR = Path(tempfile.gettempdir()) / "face-analysis"
os.environ.setdefault("DEEPFACE_HOME", "/tmp/.deepface")
UPLOAD_DIR = Path("/tmp/uploads")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


DB_PATH = Path("/tmp/database.db")

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

MAX_UPLOAD_BYTES = 4* 1024 * 1024

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FACE_APP_SECRET",
    "replace-with-a-secure-random-secret"
)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

@contextmanager
def db():
    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=20
    )

    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def init_db():

    with db() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                dominant_expression TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                face_count INTEGER NOT NULL
            )
        """)


init_db()

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )



def analyze_image(path):
    try:
        from deepface import DeepFace

        # Validate image
        image_bytes = Path(path).read_bytes()

        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Invalid or corrupted image.")

        height, width = image.shape[:2]

        if width < 80 or height < 80:
            raise ValueError("Image resolution is too small.")

        # Analyze facial expression
        results = DeepFace.analyze(
            img_path=image,
            actions=["emotion"],
            enforce_detection=True,
            detector_backend="opencv",
            silent=True
        )

        if isinstance(results, dict):
            results = [results]

        if not results:
            raise ValueError("No face detected.")

        faces = []

        for item in results:
            scores = item.get("emotion", {})

            if not scores:
                continue

            faces.append({
                "dominant": str(
                    item.get("dominant_emotion", "unknown")
                ).capitalize(),

                "scores": {
                    str(key).capitalize(): round(float(value), 2)
                    for key, value in scores.items()
                },

                "region": item.get("region", {})
            })

        if not faces:
            raise ValueError("No expression scores returned.")

        return faces

    except Exception:
        logging.exception("DeepFace analysis failed")
        raise


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.route("/")
def index():

    with db() as connection:

        recent = connection.execute(
            """
            SELECT * FROM sessions
            ORDER BY id DESC LIMIT 5
            """
        ).fetchall()

        total = connection.execute(
            "SELECT COUNT(*) AS n FROM sessions"
        ).fetchone()["n"]

        week = connection.execute(
            """
            SELECT COUNT(*) AS n FROM sessions
            WHERE created_at >= ?
            """,
            (
                (
                    datetime.now() -
                    timedelta(days=7)
                ).isoformat(timespec="seconds"),
            )
        ).fetchone()["n"]

    return render_template(
        "index.html",
        recent=recent,
        total=total,
        week=week
    )


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():

    uploaded_file = request.files.get("image")

    if not uploaded_file or not uploaded_file.filename:

        flash("Please select an image first.", "error")

        return redirect(url_for("index"))

    if not allowed_file(uploaded_file.filename):

        flash(
            "Please upload PNG, JPG, JPEG or WEBP.",
            "error"
        )

        return redirect(url_for("index"))

    filename = secure_filename(uploaded_file.filename)

    if not filename:
        flash("Invalid filename.", "error")
        return redirect(url_for("index"))

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    image_path = UPLOAD_DIR / f"{timestamp}_{filename}"

    try:

        uploaded_file.save(image_path)

        if image_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("Image exceeds the upload limit.")

        faces = analyze_image(image_path)

        if not faces:
            raise ValueError("No face was detected.")

        primary = faces[0]

        created = datetime.now().isoformat(
            timespec="seconds"
        )

        with db() as connection:

            cursor = connection.execute(
                """
                INSERT INTO sessions (
                    created_at,
                    filename,
                    dominant_expression,
                    scores_json,
                    face_count
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    created,
                    filename,
                    primary["dominant"],
                    json.dumps(primary["scores"]),
                    len(faces)
                )
            )

            session_id = cursor.lastrowid

        return render_template(
            "result.html",
            faces=faces,
            filename=filename,
            session_id=session_id,
            created=created
        )

    except Exception as error:

        app.logger.exception(
            "Face analysis failed: %s", error
        )

        if "No face" in str(error):
            message = (
                "No face detected. "
                "Try a clear front-facing photograph."
            )
        else:
         message = (
        f"Analysis failed: {type(error).__name__}: "
        f"{str(error)[:300]}"
        )

        flash(message, "error")

        return redirect(url_for("index"))

    finally:

        try:
            image_path.unlink(missing_ok=True)
        except OSError:
            app.logger.warning(
                "Could not remove temporary upload."
            )


# --------------------------------------------------
# CAMERA
# --------------------------------------------------

@app.route("/camera", methods=["POST"])
def camera():

    return analyze()


# --------------------------------------------------
# REPORTS
# --------------------------------------------------

@app.route("/reports")
def reports():

    since = (
        datetime.now() - timedelta(days=7)
    ).isoformat(timespec="seconds")

    with db() as connection:

        rows = connection.execute(
            """
            SELECT * FROM sessions
            WHERE created_at >= ?
            ORDER BY created_at DESC
            """,
            (since,)
        ).fetchall()

        total = connection.execute(
            "SELECT COUNT(*) AS n FROM sessions"
        ).fetchone()["n"]

    counts = {}

    for row in rows:

        expression = row["dominant_expression"]

        counts[expression] = (
            counts.get(expression, 0) + 1
        )

    return render_template(
        "reports.html",
        rows=rows,
        counts=counts,
        total=total
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "app": "Face Analysis",
        "model": "DeepFace emotion analysis"
    })


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "status": "error",
        "message": "Image too large. Please upload an image smaller than 4 MB."
    }), 413

@app.errorhandler(500)
def internal_error(error):

    app.logger.exception("Internal server error")

    return jsonify({
        "status": "error",
        "message": "An internal server error occurred."
    }), 500


# --------------------------------------------------
# LOCAL DEVELOPMENT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )


@app.route("/debug/runtime")
def debug_runtime():

    import importlib
    import sys

    modules = [
        "numpy",
        "cv2",
        "deepface",
        "tensorflow"
    ]

    results = {}

    for module in modules:
        try:
            imported = importlib.import_module(module)
            results[module] = {
                "loaded": True,
                "version": getattr(imported, "__version__", "unknown")
            }
        except Exception as exc:
            results[module] = {
                "loaded": False,
                "error": f"{type(exc).__name__}: {str(exc)[:250]}"
            }

    return jsonify({
        "python": sys.version,
        "modules": results
    })
