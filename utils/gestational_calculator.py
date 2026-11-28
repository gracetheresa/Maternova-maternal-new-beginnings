"""Gestational-age maths for Maternova.

Dating convention
-----------------
* Naegele-style rule: EDD = LMP + 280 days (40 weeks).
* The EDD is the single source of truth.  When a clinician has re-dated the
  pregnancy by ultrasound, the stored EDD is the ultrasound EDD and the
  gestational age is derived from it:  GA(days) = 280 - (EDD - date).
* Trimesters are decided on *completed* weeks:
  T1 = 0w0d-12w6d, T2 = 13w0d-27w6d, T3 = 28w0d onwards.

References
----------
* ACOG Committee Opinion No. 700 (2017), "Methods for Estimating the Due Date".
* ACOG Committee Opinion No. 579 (2013), "Definition of Term Pregnancy".
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta

PREGNANCY_DAYS = 280  # 40 weeks


def get_today() -> date:
    """Today's date in the configured timezone (env MATERNOVA_TZ, default Asia/Kolkata)."""
    tz_name = os.environ.get("MATERNOVA_TZ", "Asia/Kolkata")
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(tz_name)).date()
    except Exception:  # tzdata missing / bad name -> fall back to UTC
        return datetime.utcnow().date()


def edd_from_lmp(lmp: date) -> date:
    return lmp + timedelta(days=PREGNANCY_DAYS)


def lmp_from_edd(edd: date) -> date:
    """The 'effective LMP' implied by an EDD (used for ultrasound-dated pregnancies)."""
    return edd - timedelta(days=PREGNANCY_DAYS)


@dataclass(frozen=True)
class GestationalAge:
    total_days: int

    @property
    def weeks(self) -> int:
        return self.total_days // 7

    @property
    def days(self) -> int:
        return self.total_days % 7

    @property
    def text(self) -> str:
        return f"{self.weeks}w {self.days}d"

    @property
    def trimester(self) -> int:
        return trimester_from_days(self.total_days)


def gestational_age_days(edd: date, on_date: date) -> int:
    """Gestational age in days on ``on_date`` for a pregnancy with the given EDD."""
    return PREGNANCY_DAYS - (edd - on_date).days


def gestational_age(edd: date, on_date: date | None = None) -> GestationalAge:
    return GestationalAge(gestational_age_days(edd, on_date or get_today()))


def trimester_from_days(ga_days: int) -> int:
    """1, 2 or 3.  Negative GA (before conception dating) is reported as 1."""
    weeks = ga_days // 7
    if weeks < 13:
        return 1
    if weeks < 28:
        return 2
    return 3


TRIMESTER_LABELS = {1: "First trimester", 2: "Second trimester", 3: "Third trimester"}
TRIMESTER_RANGES = {1: "Weeks 1-12", 2: "Weeks 13-27", 3: "Week 28 to delivery"}


def days_until_edd(edd: date, today: date | None = None) -> int:
    """Positive = days remaining; negative = days past the EDD."""
    return (edd - (today or get_today())).days


def term_category(ga_days: int) -> str:
    """ACOG CO 579 labels."""
    w = ga_days // 7
    if ga_days < 0:
        return "Not yet pregnant by dating"
    if w < 37:
        return "Preterm"
    if w < 39:
        return "Early term"
    if w < 41:
        return "Full term"
    if w < 42:
        return "Late term"
    return "Post term"


def progress_fraction(ga_days: int) -> float:
    return max(0.0, min(1.0, ga_days / PREGNANCY_DAYS))


def date_at_ga(edd: date, weeks: int, days: int = 0) -> date:
    """Calendar date on which the pregnancy reaches ``weeks``+``days``."""
    return edd - timedelta(days=PREGNANCY_DAYS - (weeks * 7 + days))
