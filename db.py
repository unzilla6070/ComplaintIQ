import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from dataset_config import dataset_details


DB = Path(__file__).resolve().parent / "data" / "complaints.db"
VALID_STATUSES = ("Pending", "In Progress", "Resolved")


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT UNIQUE,
            title TEXT,
            text TEXT NOT NULL,
            category TEXT,
            department TEXT,
            sentiment TEXT,
            priority TEXT,
            confidence REAL,
            dataset_key TEXT NOT NULL DEFAULT 'synthetic',
            status TEXT NOT NULL DEFAULT 'Pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS complaint_status_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            changed_at TEXT NOT NULL,
            FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE RESTRICT
        );
        CREATE TABLE IF NOT EXISTS internal_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id INTEGER NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE RESTRICT
        );
        CREATE TABLE IF NOT EXISTS department_assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id INTEGER NOT NULL,
            department TEXT NOT NULL,
            assigned_at TEXT NOT NULL,
            FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE RESTRICT
        );
    """)
    migrate_legacy_schema(con)
    return con


def migrate_legacy_schema(con):
    columns = {row["name"] for row in con.execute("PRAGMA table_info(complaints)").fetchall()}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if "ticket_id" not in columns:
        con.execute("ALTER TABLE complaints ADD COLUMN ticket_id TEXT")
    if "title" not in columns:
        con.execute("ALTER TABLE complaints ADD COLUMN title TEXT")
    if "created_at" not in columns:
        con.execute("ALTER TABLE complaints ADD COLUMN created_at TEXT")
    if "updated_at" not in columns:
        con.execute("ALTER TABLE complaints ADD COLUMN updated_at TEXT")
    if "dataset_key" not in columns:
        con.execute(
            "ALTER TABLE complaints ADD COLUMN dataset_key TEXT NOT NULL DEFAULT 'synthetic'"
        )
    con.commit()
    for row in con.execute("SELECT id, created_at, updated_at, ticket_id FROM complaints").fetchall():
        values = {
            "ticket_id": row["ticket_id"] or make_ticket_id(),
            "created_at": row["created_at"] or now,
            "updated_at": row["updated_at"] or row["created_at"] or now,
        }
        con.execute(
            "UPDATE complaints SET ticket_id=?, created_at=?, updated_at=? WHERE id=?",
            (values["ticket_id"], values["created_at"], values["updated_at"], row["id"]),
        )
    con.commit()


def make_ticket_id():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"CIQ-{stamp}-{secrets.token_hex(3).upper()}"


def save(text, result, title="", dataset_key="synthetic"):
    dataset_details(dataset_key)
    text = str(text or "").strip()
    if not text:
        raise ValueError("Complaint text is required.")
    if len(text) > 5000:
        raise ValueError("Complaint text cannot exceed 5000 characters.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con = connect()
    try:
        for _ in range(10):
            ticket = make_ticket_id()
            try:
                cur = con.execute(
                    """INSERT INTO complaints
                    (ticket_id,title,text,category,department,sentiment,priority,confidence,dataset_key,status,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        ticket, str(title).strip()[:200], text,
                        result["category"], result["department"], result["sentiment"],
                        result["priority"], float(result["confidence"]), dataset_key,
                        "Pending", now, now,
                    ),
                )
                break
            except sqlite3.IntegrityError:
                continue
        else:
            raise RuntimeError("Could not generate a unique ticket ID.")
        complaint_id = cur.lastrowid
        con.execute(
            "INSERT INTO complaint_status_history(complaint_id,status,changed_at) VALUES (?,?,?)",
            (complaint_id, "Pending", now),
        )
        con.execute(
            "INSERT INTO department_assignments(complaint_id,department,assigned_at) VALUES (?,?,?)",
            (complaint_id, result["department"], now),
        )
        con.commit()
        return ticket
    finally:
        con.close()


def all_rows(dataset_key=None):
    con = connect()
    try:
        if dataset_key is not None:
            dataset_details(dataset_key)
        return [dict(row) for row in con.execute(
            "SELECT * FROM complaints WHERE (? IS NULL OR dataset_key=?) "
            "ORDER BY created_at DESC, id DESC",
            (dataset_key, dataset_key),
        ).fetchall()]
    finally:
        con.close()


def get_by_ticket(ticket_id):
    con = connect()
    try:
        row = con.execute(
            "SELECT * FROM complaints WHERE ticket_id=?", (str(ticket_id).strip(),)
        ).fetchone()
        if not row:
            return None
        complaint = dict(row)
        complaint["status_history"] = [dict(r) for r in con.execute(
            "SELECT status,changed_at FROM complaint_status_history WHERE complaint_id=? ORDER BY changed_at,id",
            (row["id"],),
        ).fetchall()]
        complaint["notes"] = [dict(r) for r in con.execute(
            "SELECT note,created_at FROM internal_notes WHERE complaint_id=? ORDER BY created_at,id",
            (row["id"],),
        ).fetchall()]
        complaint["assignments"] = [dict(r) for r in con.execute(
            "SELECT department,assigned_at FROM department_assignments WHERE complaint_id=? ORDER BY assigned_at,id",
            (row["id"],),
        ).fetchall()]
        return complaint
    finally:
        con.close()


def update_status(ticket_id, status):
    if status not in VALID_STATUSES:
        raise ValueError("Invalid complaint status.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con = connect()
    try:
        row = con.execute("SELECT id,status FROM complaints WHERE ticket_id=?", (str(ticket_id).strip(),)).fetchone()
        if not row:
            raise KeyError("Ticket not found.")
        con.execute(
            "UPDATE complaints SET status=?,updated_at=? WHERE id=?",
            (status, now, row["id"]),
        )
        if row["status"] != status:
            con.execute(
                "INSERT INTO complaint_status_history(complaint_id,status,changed_at) VALUES (?,?,?)",
                (row["id"], status, now),
            )
        con.commit()
    finally:
        con.close()


def assign_department(ticket_id, department):
    department = str(department).strip()
    if not department:
        raise ValueError("Department is required.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con = connect()
    try:
        row = con.execute("SELECT id FROM complaints WHERE ticket_id=?", (str(ticket_id).strip(),)).fetchone()
        if not row:
            raise KeyError("Ticket not found.")
        con.execute(
            "UPDATE complaints SET department=?,updated_at=? WHERE id=?",
            (department, now, row["id"]),
        )
        con.execute(
            "INSERT INTO department_assignments(complaint_id,department,assigned_at) VALUES (?,?,?)",
            (row["id"], department, now),
        )
        con.commit()
    finally:
        con.close()


def add_note(ticket_id, note):
    note = str(note or "").strip()
    if not note:
        raise ValueError("Note cannot be empty.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con = connect()
    try:
        row = con.execute("SELECT id FROM complaints WHERE ticket_id=?", (str(ticket_id).strip(),)).fetchone()
        if not row:
            raise KeyError("Ticket not found.")
        con.execute(
            "INSERT INTO internal_notes(complaint_id,note,created_at) VALUES (?,?,?)",
            (row["id"], note, now),
        )
        con.commit()
    finally:
        con.close()
