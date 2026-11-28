from datetime import date, timedelta

from utils import gestational_calculator as gc


def test_edd_is_lmp_plus_280():
    assert gc.edd_from_lmp(date(2026, 1, 1)) == date(2026, 10, 8)
    assert gc.lmp_from_edd(date(2026, 10, 8)) == date(2026, 1, 1)


def test_ga_weeks_days():
    lmp = date(2026, 1, 1)
    edd = gc.edd_from_lmp(lmp)
    ga = gc.gestational_age(edd, lmp + timedelta(days=100))
    assert (ga.weeks, ga.days, ga.text) == (14, 2, "14w 2d")
    assert gc.gestational_age(edd, lmp).total_days == 0
    assert gc.gestational_age(edd, edd).total_days == 280


def test_trimester_transitions():
    t = gc.trimester_from_days
    assert t(0) == 1 and t(12 * 7 + 6) == 1
    assert t(13 * 7) == 2 and t(27 * 7 + 6) == 2
    assert t(28 * 7) == 3 and t(40 * 7) == 3 and t(43 * 7) == 3


def test_days_until_edd_and_past():
    edd = date(2026, 10, 8)
    assert gc.days_until_edd(edd, date(2026, 10, 1)) == 7
    assert gc.days_until_edd(edd, date(2026, 10, 10)) == -2


def test_term_categories():
    c = gc.term_category
    assert c(36 * 7 + 6) == "Preterm" and c(37 * 7) == "Early term" and c(38 * 7 + 6) == "Early term"
    assert c(39 * 7) == "Full term" and c(41 * 7) == "Late term" and c(42 * 7) == "Post term"


def test_date_at_ga_roundtrip():
    edd = date(2026, 10, 8)
    d = gc.date_at_ga(edd, 28)
    assert gc.gestational_age_days(edd, d) == 28 * 7


def test_leap_year_lmp():
    assert gc.edd_from_lmp(date(2024, 2, 29)) == date(2024, 2, 29) + timedelta(days=280)
