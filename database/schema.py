"""SQLite schema for Maternova pregnancy monitoring.

Tables
------
patients      one row per pregnancy profile; ``owner_hash`` scopes it to a workspace
visits        antenatal visit records  (FK -> patients, ON DELETE CASCADE)
appointments  user-scheduled upcoming appointments (FK -> patients, ON DELETE CASCADE)
"""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
    patient_id        TEXT PRIMARY KEY,
    owner_hash        TEXT NOT NULL,
    display_name      TEXT NOT NULL CHECK (length(display_name) BETWEEN 1 AND 80),
    age               INTEGER NOT NULL CHECK (age BETWEEN 10 AND 60),
    lmp               TEXT,
    edd               TEXT NOT NULL,
    edd_source        TEXT NOT NULL CHECK (edd_source IN ('LMP (280-day rule)', 'Ultrasound-dated')),
    gravida           INTEGER CHECK (gravida IS NULL OR gravida BETWEEN 1 AND 25),
    para              INTEGER CHECK (para IS NULL OR para BETWEEN 0 AND 25),
    medical_history   TEXT NOT NULL DEFAULT '',
    pregnancy_history TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_patients_owner ON patients(owner_hash);

CREATE TABLE IF NOT EXISTS visits (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    visit_date      TEXT NOT NULL,
    ga_days         INTEGER NOT NULL,
    systolic        INTEGER NOT NULL CHECK (systolic BETWEEN 50 AND 260),
    diastolic       INTEGER NOT NULL CHECK (diastolic BETWEEN 30 AND 160),
    glucose         REAL CHECK (glucose IS NULL OR glucose BETWEEN 1 AND 40),
    glucose_type    TEXT,
    weight_kg       REAL NOT NULL CHECK (weight_kg BETWEEN 25 AND 250),
    heart_rate      INTEGER NOT NULL CHECK (heart_rate BETWEEN 30 AND 220),
    body_temp       REAL CHECK (body_temp IS NULL OR body_temp BETWEEN 30 AND 45),
    observations    TEXT NOT NULL DEFAULT '',
    clinician_notes TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_visits_patient_date ON visits(patient_id, visit_date);

CREATE TABLE IF NOT EXISTS appointments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    appt_date   TEXT NOT NULL,
    title       TEXT NOT NULL,
    notes       TEXT NOT NULL DEFAULT '',
    completed   INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_appts_patient_date ON appointments(patient_id, appt_date);
"""
