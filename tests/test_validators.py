from datetime import date, timedelta

from utils import validators as v

TODAY = date(2026, 11, 10)
EDD = TODAY + timedelta(days=200)


def good_patient(**kw):
    d = {"display_name": "Test A", "age": 28, "lmp": TODAY - timedelta(days=80), "edd_source": v.EDD_SOURCES[0], "gravida": 2, "para": 1}
    d.update(kw)
    return d


def test_patient_ok_and_edd_derived():
    c, e = v.validate_patient(good_patient(), TODAY)
    assert not e and c["edd"] == (TODAY - timedelta(days=80) + timedelta(days=280)).isoformat()


def test_patient_errors():
    for bad in ({"display_name": "  "}, {"age": 9}, {"age": "abc"}, {"lmp": TODAY + timedelta(days=1)},
                {"lmp": TODAY - timedelta(days=400)}, {"lmp": None}, {"gravida": 1, "para": 1}, {"age": float("nan")}):
        _, e = v.validate_patient(good_patient(**bad), TODAY)
        assert e, bad


def test_ultrasound_dating_uses_given_edd():
    c, e = v.validate_patient(good_patient(edd_source=v.EDD_SOURCES[1], lmp=None, edd=EDD), TODAY)
    assert not e and c["edd"] == EDD.isoformat()
    _, e = v.validate_patient(good_patient(edd_source=v.EDD_SOURCES[1], lmp=None, edd=None), TODAY)
    assert e


def visit(**kw):
    d = {"visit_date": TODAY, "systolic": 120, "diastolic": 80, "weight_kg": 65, "heart_rate": 80}
    d.update(kw)
    return d


def test_visit_ok_computes_ga():
    c, e = v.validate_visit(visit(), EDD, TODAY)
    assert not e and c["ga_days"] == 280 - 200


def test_visit_errors():
    for bad in ({"visit_date": TODAY + timedelta(days=1)}, {"visit_date": EDD - timedelta(days=300)}, {"systolic": 70, "diastolic": 80},
                {"systolic": None}, {"weight_kg": 5}, {"heart_rate": 500}, {"glucose": 5.0}, {"glucose": 99, "glucose_type": "fasting"},
                {"body_temp": 60}, {"visit_date": "nope"}):
        _, e = v.validate_visit(visit(**bad), EDD, TODAY)
        assert e, bad


def test_optional_fields_and_text_cleaning():
    c, e = v.validate_visit(visit(glucose=5.2, glucose_type="fasting", observations="ok\x00\x07 text"), EDD, TODAY)
    assert not e and c["glucose"] == 5.2 and "\x00" not in c["observations"]
    c, e = v.validate_visit(visit(glucose_type="fasting"), EDD, TODAY)
    assert not e and c["glucose"] is None and c["glucose_type"] is None


def test_appointment_and_key():
    _, e = v.validate_appointment({"appt_date": TODAY - timedelta(days=1), "title": "x"}, TODAY)
    assert e
    _, e = v.validate_appointment({"appt_date": TODAY, "title": ""}, TODAY)
    assert e
    assert v.validate_workspace_key("short") and not v.validate_workspace_key("long enough key")
