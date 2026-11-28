"""Input validation for patient profiles, antenatal visits and appointments.

Every validator returns ``(clean_dict, errors)``.  ``errors`` is a list of
human-readable strings; if it is non-empty the data must not be stored.
Ranges are *plausibility* limits (to catch typos), not clinical thresholds.
"""
from __future__ import annotations

import re
from datetime import date

from utils.gestational_calculator import (
    PREGNANCY_DAYS, edd_from_lmp, gestational_age_days, get_today, lmp_from_edd,
)

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MAX_TEXT = 2000
MAX_NAME = 80

PLAUSIBLE = {
    "age": (10, 60),
    "systolic": (50, 260),
    "diastolic": (30, 160),
    "glucose": (1.0, 40.0),       # mmol/L
    "weight_kg": (25.0, 250.0),
    "heart_rate": (30, 220),
    "body_temp": (30.0, 45.0),
}
GLUCOSE_TYPES = ("fasting", "random", "post-meal / post-load")
EDD_SOURCES = ("LMP (280-day rule)", "Ultrasound-dated")


def clean_text(value, max_len: int = MAX_TEXT) -> str:
    if value is None:
        return ""
    return _CTRL.sub("", str(value)).strip()[:max_len]


def _num(value, name, lo, hi, errors, required=False, integer=False):
    if value is None or value == "":
        if required:
            errors.append(f"{name} is required.")
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number.")
        return None
    if v != v or v in (float("inf"), float("-inf")):
        errors.append(f"{name} must be a finite number.")
        return None
    if not lo <= v <= hi:
        errors.append(f"{name} must be between {lo} and {hi}.")
        return None
    return int(round(v)) if integer else v


def _as_date(value, name, errors, required=True):
    if value in (None, ""):
        if required:
            errors.append(f"{name} is required.")
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        errors.append(f"{name} must be a valid date (YYYY-MM-DD).")
        return None


def validate_patient(data: dict, today: date | None = None, strict_dates: bool = True):
    """strict_dates=False skips 'future LMP' / 'beyond 44 weeks' checks (used when restoring old backups)."""
    today = today or get_today()
    errors: list[str] = []
    name = clean_text(data.get("display_name"), MAX_NAME)
    if not name:
        errors.append("A name or pseudonymous identifier is required.")
    age = _num(data.get("age"), "Age", *PLAUSIBLE["age"], errors, required=True, integer=True)

    source = data.get("edd_source") or EDD_SOURCES[0]
    if source not in EDD_SOURCES:
        errors.append("Dating method is invalid.")
    lmp = _as_date(data.get("lmp"), "LMP", errors, required=(source == EDD_SOURCES[0]))
    edd = _as_date(data.get("edd"), "EDD", errors, required=(source == EDD_SOURCES[1]))

    if source == EDD_SOURCES[0] and lmp:
        edd = edd_from_lmp(lmp)  # LMP dating always derives the EDD
    if source == EDD_SOURCES[1] and edd and not lmp:
        lmp = lmp_from_edd(edd)  # keep an "effective LMP" for display
    if strict_dates and lmp and lmp > today:
        errors.append("LMP cannot be in the future.")
    if edd and strict_dates:
        ga = gestational_age_days(edd, today)
        if ga > 44 * 7:
            errors.append("This pregnancy would be beyond 44 weeks; please check the dates.")
        if ga < 0 and not errors:
            errors.append("The EDD is more than 40 weeks away; please check the dates.")

    gravida = _num(data.get("gravida"), "Gravida", 1, 25, errors, integer=True)
    para = _num(data.get("para"), "Para", 0, 25, errors, integer=True)
    if gravida is not None and para is not None and para >= gravida:
        errors.append("Para must be lower than gravida (the current pregnancy counts in gravida).")

    clean = {
        "display_name": name, "age": age, "lmp": lmp.isoformat() if lmp else None,
        "edd": edd.isoformat() if edd else None, "edd_source": source,
        "gravida": gravida, "para": para,
        "medical_history": clean_text(data.get("medical_history")),
        "pregnancy_history": clean_text(data.get("pregnancy_history")),
    }
    return clean, errors


def validate_visit(data: dict, edd: date, today: date | None = None):
    today = today or get_today()
    errors: list[str] = []
    vdate = _as_date(data.get("visit_date"), "Visit date", errors)
    ga_days = None
    if vdate:
        if vdate > today:
            errors.append("Visit date cannot be in the future.")
        ga_days = gestational_age_days(edd, vdate)
        if ga_days < 0:
            errors.append("Visit date is before the start of this pregnancy.")
        elif ga_days > 44 * 7:
            errors.append("Visit date is beyond 44 weeks of gestation.")

    sbp = _num(data.get("systolic"), "Systolic BP", *PLAUSIBLE["systolic"], errors, required=True, integer=True)
    dbp = _num(data.get("diastolic"), "Diastolic BP", *PLAUSIBLE["diastolic"], errors, required=True, integer=True)
    if sbp is not None and dbp is not None and sbp <= dbp:
        errors.append("Systolic BP must be higher than diastolic BP.")
    glucose = _num(data.get("glucose"), "Blood glucose", *PLAUSIBLE["glucose"], errors)
    gtype = data.get("glucose_type")
    if glucose is not None and gtype not in GLUCOSE_TYPES:
        errors.append("Please state whether the glucose reading was fasting, random or post-meal.")
    weight = _num(data.get("weight_kg"), "Weight", *PLAUSIBLE["weight_kg"], errors, required=True)
    hr = _num(data.get("heart_rate"), "Heart rate", *PLAUSIBLE["heart_rate"], errors, required=True, integer=True)
    temp = _num(data.get("body_temp"), "Body temperature", *PLAUSIBLE["body_temp"], errors)

    clean = {
        "visit_date": vdate.isoformat() if vdate else None, "ga_days": ga_days,
        "systolic": sbp, "diastolic": dbp, "glucose": glucose,
        "glucose_type": gtype if glucose is not None else None,
        "weight_kg": weight, "heart_rate": hr, "body_temp": temp,
        "observations": clean_text(data.get("observations")),
        "clinician_notes": clean_text(data.get("clinician_notes")),
    }
    return clean, errors


def validate_appointment(data: dict, today: date | None = None):
    today = today or get_today()
    errors: list[str] = []
    adate = _as_date(data.get("appt_date"), "Appointment date", errors)
    title = clean_text(data.get("title"), 120)
    if not title:
        errors.append("Appointment title is required.")
    if adate and adate < today:
        errors.append("Appointment date cannot be in the past.")
    return {"appt_date": adate.isoformat() if adate else None, "title": title,
            "notes": clean_text(data.get("notes"), 500)}, errors


def validate_workspace_key(key: str):
    key = (key or "").strip()
    if len(key) < 8:
        return "Workspace key must be at least 8 characters."
    if len(key) > 128:
        return "Workspace key is too long."
    return None
