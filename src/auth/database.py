
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)


# ==================================================
# DATABASE CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = Path(
    os.getenv(
        "RETINA_DB_PATH",
        str(PROJECT_ROOT / "database" / "retina_ai.db")
    )
)

password_hasher = PasswordHasher()


# ==================================================
# DATABASE CONNECTION
# ==================================================

@contextmanager
def get_connection():

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                report_id TEXT,
                created_at TEXT NOT NULL,

                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_detections_user_date
            ON detections(user_id, created_at)
        """)


# ==================================================
# INPUT VALIDATION
# ==================================================

def validate_email(email):

    email = email.strip().lower()

    if len(email) > 254:
        raise ValueError("Email address is too long.")

    email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    if not re.match(email_pattern, email):
        raise ValueError("Enter a valid email address.")

    return email


# ==================================================
# USER REGISTRATION
# ==================================================

def create_user(name, email, password):

    name = name.strip()

    if not name:
        raise ValueError("Name is required.")

    if len(name) > 100:
        raise ValueError("Name must not exceed 100 characters.")

    email = validate_email(email)

    if not password or len(password) < 8:
        raise ValueError(
            "Password must contain at least 8 characters."
        )

    if len(password) > 128:
        raise ValueError(
            "Password must not exceed 128 characters."
        )

    password_hash = password_hasher.hash(password)

    try:

        with get_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO users (
                    name,
                    email,
                    password_hash,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    name,
                    email,
                    password_hash,
                    datetime.now(timezone.utc).isoformat()
                )
            )

            return cursor.lastrowid

    except sqlite3.IntegrityError as error:

        raise ValueError(
            "An account with this email already exists."
        ) from error


# ==================================================
# USER AUTHENTICATION
# ==================================================

def authenticate_user(email, password):

    if not isinstance(email, str) or not isinstance(password, str):
        return None

    try:
        email = validate_email(email)
    except ValueError:
        return None

    if not password:
        return None

    with get_connection() as connection:

        user = connection.execute(
            """
            SELECT
                id,
                name,
                email,
                password_hash
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

        if user is None:
            return None

        try:

            password_hasher.verify(
                user["password_hash"],
                password
            )

        except (
            VerifyMismatchError,
            VerificationError,
            InvalidHashError
        ):
            return None

        if password_hasher.check_needs_rehash(
            user["password_hash"]
        ):

            new_hash = password_hasher.hash(password)

            connection.execute(
                """
                UPDATE users
                SET password_hash = ?
                WHERE id = ?
                """,
                (new_hash, user["id"])
            )

        return {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"]
        }


# ==================================================
# SAVE DETECTION HISTORY
# ==================================================

def save_detection(
    user_id,
    filename,
    predicted_class,
    confidence,
    probabilities,
    report_id=None
):

    confidence = float(confidence)

    if not 0 <= confidence <= 100:
        raise ValueError("Confidence must be between 0 and 100.")

    if not isinstance(probabilities, dict):
        raise ValueError("Probabilities must be a dictionary.")

    probabilities_json = json.dumps(probabilities)

    with get_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO detections (
                user_id,
                filename,
                predicted_class,
                confidence,
                probabilities_json,
                report_id,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                filename,
                predicted_class,
                confidence,
                probabilities_json,
                report_id,
                datetime.now(timezone.utc).isoformat()
            )
        )

        return cursor.lastrowid


# ==================================================
# UPDATE DETECTION WITH PDF REPORT ID
# ==================================================

def update_detection_report_id(user_id, detection_id, report_id):

    if not report_id or not str(report_id).strip():
        raise ValueError("Report ID is required.")

    with get_connection() as connection:

        cursor = connection.execute(
            """
            UPDATE detections
            SET report_id = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                str(report_id).strip(),
                detection_id,
                user_id
            )
        )

        return cursor.rowcount == 1

# ==================================================
# GET USER-SPECIFIC DETECTION HISTORY
# ==================================================

def get_user_detections(user_id, limit=100):

    limit = max(1, min(int(limit), 500))

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                filename,
                predicted_class,
                confidence,
                probabilities_json,
                report_id,
                created_at
            FROM detections
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (user_id, limit)
        ).fetchall()

        results = []

        for row in rows:

            record = dict(row)

            record["probabilities"] = json.loads(
                record.pop("probabilities_json")
            )

            results.append(record)

        return results
