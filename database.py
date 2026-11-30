import sqlite3
import json
from pathlib import Path


# =========================================================
# DATABASE LOCATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "mental_health.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():
    """
    Create and return a SQLite database connection.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH
    )

    conn.row_factory = sqlite3.Row

    return conn


# =========================================================
# INITIALIZE DATABASE
# =========================================================

def init_database():
    """
    Create all required database tables if they do not exist.
    """

    conn = get_connection()
    cursor = conn.cursor()

    # -----------------------------------------------------
    # USERS
    # -----------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE,
            password_hash TEXT,
            created_at TEXT
        )
        """
    )

    # -----------------------------------------------------
    # PATIENTS
    # -----------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER,

            name TEXT NOT NULL,
            gender TEXT,
            age_group TEXT,
            ethnicity TEXT,

            concerns TEXT,

            communication_style TEXT,
            background TEXT,

            created_at TEXT,

            FOREIGN KEY (user_id)
            REFERENCES users(id)
        )
        """
    )

    # -----------------------------------------------------
    # SESSIONS
    # -----------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            patient_id INTEGER NOT NULL,
            user_id INTEGER,

            started_at TEXT,
            ended_at TEXT,

            summary_json TEXT,

            overall_score INTEGER,

            feedback_json TEXT,

            FOREIGN KEY (patient_id)
            REFERENCES patients(id),

            FOREIGN KEY (user_id)
            REFERENCES users(id)
        )
        """
    )

    # -----------------------------------------------------
    # MESSAGES
    # -----------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id INTEGER NOT NULL,

            role TEXT NOT NULL,
            content TEXT NOT NULL,

            created_at TEXT,

            FOREIGN KEY (session_id)
            REFERENCES sessions(id)
        )
        """
    )

    conn.commit()
    conn.close()


# =========================================================
# USER FUNCTIONS
# =========================================================

def create_user(
    email,
    password_hash,
    created_at
):
    """
    Create a new user.

    Returns:
        user_id if successful
        None if email already exists
    """

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            INSERT INTO users (
                email,
                password_hash,
                created_at
            )
            VALUES (?, ?, ?)
            """,
            (
                email,
                password_hash,
                created_at
            )
        )

        user_id = cursor.lastrowid

        conn.commit()
        conn.close()

        return user_id

    except sqlite3.IntegrityError:

        conn.close()

        return None


def get_user_by_email(
    email
):
    """
    Retrieve one user by email.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM users
        WHERE email = ?
        """,
        (email,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return None

    return dict(row)


def get_user(
    user_id
):
    """
    Retrieve one user by ID.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM users
        WHERE id = ?
        """,
        (user_id,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return None

    return dict(row)


# =========================================================
# PATIENT FUNCTIONS
# =========================================================

def create_patient(
    name,
    gender,
    age_group,
    ethnicity,
    concerns,
    communication_style,
    background,
    created_at,
    user_id=None
):
    """
    Create a new simulated patient.

    concerns is stored as JSON text.
    """

    conn = get_connection()
    cursor = conn.cursor()

    concerns_json = json.dumps(
        concerns
    )

    cursor.execute(
        """
        INSERT INTO patients (
            user_id,
            name,
            gender,
            age_group,
            ethnicity,
            concerns,
            communication_style,
            background,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            name,
            gender,
            age_group,
            ethnicity,
            concerns_json,
            communication_style,
            background,
            created_at
        )
    )

    patient_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return patient_id


def get_all_patients(
    user_id=None
):
    """
    Get all patients.

    If user_id is supplied, only return patients
    belonging to that user.
    """

    conn = get_connection()
    cursor = conn.cursor()

    if user_id is None:

        cursor.execute(
            """
            SELECT *
            FROM patients
            ORDER BY id DESC
            """
        )

    else:

        cursor.execute(
            """
            SELECT *
            FROM patients
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,)
        )

    rows = cursor.fetchall()

    conn.close()

    patients = []

    for row in rows:

        patient = dict(row)

        try:
            patient["concerns"] = json.loads(
                patient["concerns"]
            )
        except Exception:
            patient["concerns"] = []

        patients.append(
            patient
        )

    return patients


def get_patient(
    patient_id
):
    """
    Get one patient by ID.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM patients
        WHERE id = ?
        """,
        (patient_id,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return None

    patient = dict(row)

    try:
        patient["concerns"] = json.loads(
            patient["concerns"]
        )
    except Exception:
        patient["concerns"] = []

    return patient


def delete_patient(
    patient_id
):
    """
    Delete a patient and all associated
    sessions and messages.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id
        FROM sessions
        WHERE patient_id = ?
        """,
        (patient_id,)
    )

    session_rows = cursor.fetchall()

    session_ids = [
        row["id"]
        for row in session_rows
    ]

    for session_id in session_ids:

        cursor.execute(
            """
            DELETE FROM messages
            WHERE session_id = ?
            """,
            (session_id,)
        )

    cursor.execute(
        """
        DELETE FROM sessions
        WHERE patient_id = ?
        """,
        (patient_id,)
    )

    cursor.execute(
        """
        DELETE FROM patients
        WHERE id = ?
        """,
        (patient_id,)
    )

    conn.commit()
    conn.close()


# =========================================================
# SESSION FUNCTIONS
# =========================================================

def create_session(
    patient_id,
    started_at,
    user_id=None
):
    """
    Create a new counseling session.

    Important:
    This should only be called after the first
    Gemini patient response succeeds.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO sessions (
            patient_id,
            user_id,
            started_at
        )
        VALUES (?, ?, ?)
        """,
        (
            patient_id,
            user_id,
            started_at
        )
    )

    session_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return session_id


def complete_session(
    session_id,
    ended_at,
    summary,
    overall_score,
    feedback
):
    """
    Mark a counseling session as completed.

    A completed session has:
    - ended_at
    - summary
    - overall score
    - feedback
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE sessions
        SET
            ended_at = ?,
            summary_json = ?,
            overall_score = ?,
            feedback_json = ?
        WHERE id = ?
        """,
        (
            ended_at,
            json.dumps(summary),
            overall_score,
            json.dumps(feedback),
            session_id
        )
    )

    conn.commit()
    conn.close()


def get_sessions_for_patient(
    patient_id
):
    """
    Get COMPLETED sessions for a patient.

    Only sessions with ended_at IS NOT NULL
    are counted as real completed sessions.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sessions
        WHERE patient_id = ?
        AND ended_at IS NOT NULL
        ORDER BY id DESC
        """,
        (patient_id,)
    )

    rows = cursor.fetchall()

    conn.close()

    sessions = []

    for row in rows:

        session = dict(row)

        if session["summary_json"]:

            try:
                session["summary"] = json.loads(
                    session["summary_json"]
                )
            except Exception:
                session["summary"] = None

        else:

            session["summary"] = None

        if session["feedback_json"]:

            try:
                session["feedback"] = json.loads(
                    session["feedback_json"]
                )
            except Exception:
                session["feedback"] = None

        else:

            session["feedback"] = None

        sessions.append(
            session
        )

    return sessions


def get_all_sessions_for_patient(
    patient_id
):
    """
    Get all sessions including unfinished ones.

    Useful for debugging or cleanup.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sessions
        WHERE patient_id = ?
        ORDER BY id DESC
        """,
        (patient_id,)
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


def get_session(
    session_id
):
    """
    Get one session by ID.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM sessions
        WHERE id = ?
        """,
        (session_id,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return None

    session = dict(row)

    if session["summary_json"]:

        try:
            session["summary"] = json.loads(
                session["summary_json"]
            )
        except Exception:
            session["summary"] = None

    else:

        session["summary"] = None

    if session["feedback_json"]:

        try:
            session["feedback"] = json.loads(
                session["feedback_json"]
            )
        except Exception:
            session["feedback"] = None

    else:

        session["feedback"] = None

    return session


def delete_session(
    session_id
):
    """
    Delete one session and all its messages.

    Used when:
    - user cancels the session
    - Gemini fails before completion
    - session should not count as completed
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM messages
        WHERE session_id = ?
        """,
        (session_id,)
    )

    cursor.execute(
        """
        DELETE FROM sessions
        WHERE id = ?
        """,
        (session_id,)
    )

    conn.commit()
    conn.close()


def delete_all_unfinished_sessions():
    """
    Delete all unfinished sessions and their messages.

    Mainly used for cleanup/debugging.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id
        FROM sessions
        WHERE ended_at IS NULL
        """
    )

    rows = cursor.fetchall()

    session_ids = [
        row["id"]
        for row in rows
    ]

    for session_id in session_ids:

        cursor.execute(
            """
            DELETE FROM messages
            WHERE session_id = ?
            """,
            (session_id,)
        )

    cursor.execute(
        """
        DELETE FROM sessions
        WHERE ended_at IS NULL
        """
    )

    conn.commit()
    conn.close()


# =========================================================
# MESSAGE FUNCTIONS
# =========================================================

def save_message(
    session_id,
    role,
    content,
    created_at
):
    """
    Save one conversation message.

    role should usually be:
    - patient
    - counselor
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO messages (
            session_id,
            role,
            content,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            session_id,
            role,
            content,
            created_at
        )
    )

    message_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return message_id


def get_messages_for_session(
    session_id
):
    """
    Get all messages for a session
    in chronological order.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,)
    )

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


def delete_messages_for_session(
    session_id
):
    """
    Delete all messages belonging
    to one session.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM messages
        WHERE session_id = ?
        """,
        (session_id,)
    )

    conn.commit()
    conn.close()


# =========================================================
# DEBUG / UTILITY FUNCTIONS
# =========================================================

def count_completed_sessions(
    patient_id
):
    """
    Count only completed sessions.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COUNT(*) AS count
        FROM sessions
        WHERE patient_id = ?
        AND ended_at IS NOT NULL
        """,
        (patient_id,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return 0

    return row["count"]


def count_messages_for_session(
    session_id
):
    """
    Count messages in a session.
    """

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COUNT(*) AS count
        FROM messages
        WHERE session_id = ?
        """,
        (session_id,)
    )

    row = cursor.fetchone()

    conn.close()

    if row is None:
        return 0

    return row["count"]