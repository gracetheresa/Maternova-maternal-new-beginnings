import json
from datetime import date, timedelta

import pytest

from database.db_manager import DatabaseError, DatabaseManager, NotFoundError, owner_hash
from utils import validators as v

TODAY = date.today()


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "t.db")


def mk(db, owner, name="P"):
    clean, e = v.validate_patient({"display_name": name, "age": 30, "lmp": TODAY - timedelta(days=90),
                                   "edd_source": v.EDD_SOURCES[0], "gravida": 1, "para": 0}, TODAY)
    assert not e
    return db.create_patient(owner, clean), date.fromisoformat(clean["edd"])


def add_visit(db, owner, pid, edd, days_ago=0, **kw):
    d = {"visit_date": TODAY - timedelta(days=days_ago), "systolic": 120, "diastolic": 80, "weight_kg": 65, "heart_rate": 80}
    d.update(kw)
    clean, e = v.validate_visit(d, edd, TODAY)
    assert not e, e
    return db.add_visit(owner, pid, clean)


def test_unique_ids_and_roundtrip(db):
    o = owner_hash("workspace-one")
    ids = {mk(db, o, f"P{i}")[0] for i in range(25)}
    assert len(ids) == 25 and all(i.startswith("MTV-") for i in ids)
    pid = next(iter(ids))
    assert db.get_patient(o, pid)["age"] == 30 and "owner_hash" not in db.get_patient(o, pid)


def test_visits_chronological_and_retrieval(db):
    o = owner_hash("workspace-one")
    pid, edd = mk(db, o)
    add_visit(db, o, pid, edd, 0, systolic=130)
    add_visit(db, o, pid, edd, 20, systolic=110, glucose=5.3, glucose_type="fasting")
    add_visit(db, o, pid, edd, 10)
    vs = db.list_visits(o, pid)
    assert [x["visit_date"] for x in vs] == sorted(x["visit_date"] for x in vs) and len(vs) == 3
    assert vs[0]["systolic"] == 110 and vs[0]["glucose"] == 5.3 and vs[1]["glucose"] is None


def test_patient_data_isolation(db):
    a, b = owner_hash("workspace-one"), owner_hash("workspace-two")
    pid, edd = mk(db, a)
    add_visit(db, a, pid, edd)
    assert db.list_patients(b) == []
    for call in (lambda: db.get_patient(b, pid), lambda: db.list_visits(b, pid), lambda: db.list_appointments(b, pid),
                 lambda: add_visit(db, b, pid, edd), lambda: db.delete_patient(b, pid), lambda: db.update_patient(b, pid, {})):
        with pytest.raises(NotFoundError):
            call()
    assert len(db.list_visits(a, pid)) == 1  # untouched


def test_sql_injection_is_inert(db):
    o = owner_hash("workspace-one")
    clean, _ = v.validate_patient({"display_name": "x'); DROP TABLE patients;--", "age": 30, "lmp": TODAY - timedelta(days=50),
                                   "edd_source": v.EDD_SOURCES[0]}, TODAY)
    pid = db.create_patient(o, clean)
    assert db.get_patient(o, pid)["display_name"].startswith("x'); DROP")
    assert len(db.list_patients(o)) == 1
    assert db.list_patients("' OR '1'='1") == []


def test_constraints_reject_bad_rows(db):
    o = owner_hash("workspace-one")
    pid, edd = mk(db, o)
    with pytest.raises(DatabaseError):
        db.add_visit(o, pid, {"visit_date": "2026-01-01", "ga_days": 10, "systolic": 999, "diastolic": 80, "weight_kg": 60, "heart_rate": 70})


def test_cascade_delete(db):
    o = owner_hash("workspace-one")
    pid, edd = mk(db, o)
    add_visit(db, o, pid, edd)
    db.add_appointment(o, pid, {"appt_date": (TODAY + timedelta(days=3)).isoformat(), "title": "Scan", "notes": ""})
    db.delete_patient(o, pid)
    with db._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM visits").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == 0


def test_appointments(db):
    o = owner_hash("workspace-one")
    pid, _ = mk(db, o)
    aid = db.add_appointment(o, pid, {"appt_date": (TODAY + timedelta(days=3)).isoformat(), "title": "Scan", "notes": "n"})
    db.set_appointment_completed(o, pid, aid)
    assert db.list_appointments(o, pid)[0]["completed"] == 1
    db.delete_appointment(o, pid, aid)
    assert db.list_appointments(o, pid) == []


def test_export_import_roundtrip_and_isolation(db):
    a, b = owner_hash("workspace-one"), owner_hash("workspace-two")
    pid, edd = mk(db, a, "Alpha")
    add_visit(db, a, pid, edd, 5, glucose=5.0, glucose_type="random")
    payload = db.export_workspace(a)
    assert db.import_workspace(b, payload) == 1
    new = db.list_patients(b)[0]
    assert new["patient_id"] != pid and len(db.list_visits(b, new["patient_id"])) == 1
    for bad in ("not json", json.dumps({"app": "other", "patients": []}), json.dumps({"app": "maternova", "patients": [{"display_name": ""}]})):
        with pytest.raises(DatabaseError):
            db.import_workspace(b, bad)


def test_owner_hash_deterministic_not_plaintext():
    assert owner_hash("abc12345") == owner_hash(" abc12345 ") != owner_hash("abc12346")
    assert "abc12345" not in owner_hash("abc12345")
