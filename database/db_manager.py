"""SQLite access layer.

* All SQL is parameterised (no string-built queries).
* Every read/write that touches a patient first checks ``owner_hash``; a
  workspace can never read, change or delete another workspace's rows.
* A new connection is opened per operation (safe with Streamlit's threads).

PERSISTENCE WARNING: on Streamlit Community Cloud the local file system is
ephemeral - the database is wiped on redeploy, reboot or instance replacement.
Use the JSON export/import in the app (or an external database) for anything
you need to keep.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from database.schema import SCHEMA_SQL, SCHEMA_VERSION
from utils.validators import validate_appointment, validate_patient

DEFAULT_DB_PATH = Path(os.environ.get("MATERNOVA_DB_PATH", Path(__file__).resolve().parent.parent / "data" / "maternova.db"))
_APP_SALT = os.environ.get("MATERNOVA_SALT", "maternova-workspace-v1").encode()


class DatabaseError(Exception):
    """Storage failure (message is safe to show to the user)."""


class NotFoundError(DatabaseError):
    """Record missing - or not owned by this workspace."""


def owner_hash(workspace_key: str) -> str:
    """One-way hash of the workspace key; the key itself is never stored."""
    return hashlib.pbkdf2_hmac("sha256", workspace_key.strip().encode(), _APP_SALT, 200_000).hex()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        try:
            if str(self.db_path) != ":memory:":
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()
        except (OSError, sqlite3.Error) as e:
            raise DatabaseError(f"Could not initialise the database: {e}") from e

    # ── connection plumbing ──────────────────────────────────────────────
    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except sqlite3.IntegrityError as e:
            conn.rollback()
            raise DatabaseError(f"Record rejected by database constraints: {e}") from e
        except sqlite3.Error as e:
            conn.rollback()
            raise DatabaseError(f"Database error: {e}") from e
        finally:
            conn.close()

    def _init_schema(self):
        with self._conn() as c:
            c.executescript(SCHEMA_SQL)
            c.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('version', ?)", (str(SCHEMA_VERSION),))

    def _assert_owner(self, c, owner, patient_id):
        row = c.execute("SELECT 1 FROM patients WHERE patient_id = ? AND owner_hash = ?", (patient_id, owner)).fetchone()
        if row is None:
            raise NotFoundError("Patient not found in this workspace.")

    # ── patients ─────────────────────────────────────────────────────────
    def create_patient(self, owner: str, clean: dict) -> str:
        now = _now()
        with self._conn() as c:
            for _ in range(5):
                pid = "MTV-" + secrets.token_hex(4).upper()
                if c.execute("SELECT 1 FROM patients WHERE patient_id = ?", (pid,)).fetchone() is None:
                    break
            else:
                raise DatabaseError("Could not generate a unique patient ID.")
            c.execute(
                """INSERT INTO patients(patient_id, owner_hash, display_name, age, lmp, edd, edd_source,
                   gravida, para, medical_history, pregnancy_history, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (pid, owner, clean["display_name"], clean["age"], clean["lmp"], clean["edd"], clean["edd_source"],
                 clean["gravida"], clean["para"], clean["medical_history"], clean["pregnancy_history"], now, now))
        return pid

    def update_patient(self, owner, patient_id, clean: dict):
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            c.execute(
                """UPDATE patients SET display_name=?, age=?, lmp=?, edd=?, edd_source=?, gravida=?, para=?,
                   medical_history=?, pregnancy_history=?, updated_at=? WHERE patient_id=? AND owner_hash=?""",
                (clean["display_name"], clean["age"], clean["lmp"], clean["edd"], clean["edd_source"],
                 clean["gravida"], clean["para"], clean["medical_history"], clean["pregnancy_history"],
                 _now(), patient_id, owner))

    def get_patient(self, owner, patient_id) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT * FROM patients WHERE patient_id=? AND owner_hash=?", (patient_id, owner)).fetchone()
        if row is None:
            raise NotFoundError("Patient not found in this workspace.")
        d = dict(row)
        d.pop("owner_hash", None)
        return d

    def list_patients(self, owner) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT patient_id, display_name, edd, age FROM patients WHERE owner_hash=? "
                             "ORDER BY created_at DESC", (owner,)).fetchall()
        return [dict(r) for r in rows]

    def delete_patient(self, owner, patient_id):
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            c.execute("DELETE FROM patients WHERE patient_id=? AND owner_hash=?", (patient_id, owner))

    # ── visits ───────────────────────────────────────────────────────────
    _VISIT_COLS = ("visit_date", "ga_days", "systolic", "diastolic", "glucose", "glucose_type", "weight_kg",
                   "heart_rate", "body_temp", "observations", "clinician_notes")

    def add_visit(self, owner, patient_id, clean: dict) -> int:
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            cur = c.execute(
                f"INSERT INTO visits(patient_id, {', '.join(self._VISIT_COLS)}, created_at) "
                f"VALUES (?, {', '.join('?' * len(self._VISIT_COLS))}, ?)",
                (patient_id, *[clean.get(k) for k in self._VISIT_COLS], _now()))
            return cur.lastrowid

    def list_visits(self, owner, patient_id) -> list[dict]:
        """Chronological (oldest first)."""
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            rows = c.execute("SELECT * FROM visits WHERE patient_id=? ORDER BY visit_date ASC, id ASC", (patient_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_visit(self, owner, patient_id, visit_id):
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            c.execute("DELETE FROM visits WHERE id=? AND patient_id=?", (visit_id, patient_id))

    # ── appointments ─────────────────────────────────────────────────────
    def add_appointment(self, owner, patient_id, clean: dict) -> int:
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            cur = c.execute("INSERT INTO appointments(patient_id, appt_date, title, notes, created_at) VALUES (?,?,?,?,?)",
                            (patient_id, clean["appt_date"], clean["title"], clean["notes"], _now()))
            return cur.lastrowid

    def list_appointments(self, owner, patient_id) -> list[dict]:
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            rows = c.execute("SELECT * FROM appointments WHERE patient_id=? ORDER BY appt_date ASC, id ASC", (patient_id,)).fetchall()
        return [dict(r) for r in rows]

    def set_appointment_completed(self, owner, patient_id, appt_id, completed=True):
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            c.execute("UPDATE appointments SET completed=? WHERE id=? AND patient_id=?", (int(completed), appt_id, patient_id))

    def delete_appointment(self, owner, patient_id, appt_id):
        with self._conn() as c:
            self._assert_owner(c, owner, patient_id)
            c.execute("DELETE FROM appointments WHERE id=? AND patient_id=?", (appt_id, patient_id))

    # ── backup / restore (mitigates ephemeral cloud storage) ─────────────
    def export_workspace(self, owner) -> str:
        out = {"app": "maternova", "schema_version": SCHEMA_VERSION, "exported_at": _now(), "patients": []}
        for p in self.list_patients(owner):
            rec = self.get_patient(owner, p["patient_id"])
            rec["visits"] = [{k: v for k, v in x.items() if k not in ("id", "patient_id")}
                             for x in self.list_visits(owner, p["patient_id"])]
            rec["appointments"] = [{k: v for k, v in x.items() if k not in ("id", "patient_id")}
                                   for x in self.list_appointments(owner, p["patient_id"])]
            out["patients"].append(rec)
        return json.dumps(out, indent=2)

    def import_workspace(self, owner, payload: str) -> int:
        """Restore from an export.  Everything is re-validated; patients get fresh IDs.  Returns count."""
        try:
            data = json.loads(payload)
            patients = data["patients"]
            assert data.get("app") == "maternova" and isinstance(patients, list)
        except Exception as e:
            raise DatabaseError("This file is not a valid Maternova export.") from e
        n = 0
        for rec in patients[:200]:
            clean, errs = validate_patient(rec, strict_dates=False)
            if errs:
                raise DatabaseError(f"Invalid patient in file ({rec.get('display_name', '?')}): {errs[0]}")
            pid = self.create_patient(owner, clean)
            for v in rec.get("visits", [])[:2000]:
                v = {k: v.get(k) for k in self._VISIT_COLS}
                if v["ga_days"] is None or v["visit_date"] is None or v["systolic"] is None:
                    raise DatabaseError("A visit record in the file is incomplete.")
                self.add_visit(owner, pid, v)
            for a in rec.get("appointments", [])[:500]:
                self.add_appointment(owner, pid, {"appt_date": a["appt_date"], "title": str(a["title"])[:120],
                                                  "notes": str(a.get("notes", ""))[:500]})
            n += 1
        return n

