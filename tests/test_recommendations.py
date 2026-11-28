import numpy as np
import pytest

from modules import clinical_recommendations as r
from modules.pregnancy_monitoring import bp_chart, glucose_chart, hr_chart, weight_chart, _visits_df
from modules.pregnancy_timeline import suggested_schedule, timeline_figure, upcoming_appointments, milestones_with_status
from datetime import date, timedelta


def mctx(cls, **inp):
    base = {"age": 28, "systolic_bp": 118, "diastolic_bp": 76, "glucose": 5.0, "glucose_type": None, "body_temp": 36.8, "heart_rate": 78}
    base.update(inp)
    probs = [0.05, 0.05, 0.05]
    probs[cls] = 0.9
    return r.make_context("maternal", cls, probs, base)


def fctx(cls, **inp):
    base = {"baseline": 135, "severe_decel": 0.0, "prolonged_decel": 0.0}
    base.update(inp)
    probs = [0.05] * 3
    probs[cls] = 0.9
    return r.make_context("fetal", cls, probs, base)


def test_maternal_low_mid_high():
    low = r.build_maternal_recommendations(mctx(0))
    assert low["tone"] == "green" and not low["show_urgent_banner"] and any("routine antenatal care" in s.lower() for s in low["steps"])
    mid = r.build_maternal_recommendations(mctx(1, systolic_bp=145))
    assert mid["tone"] == "amber" and any("clinical review" in s.lower() for s in mid["steps"])
    assert any("Raised blood pressure" in s for s in mid["steps"])
    high = r.build_maternal_recommendations(mctx(2, systolic_bp=170, diastolic_bp=112))
    assert high["tone"] == "red" and high["show_urgent_banner"] and any("prompt medical assessment" in s.lower() for s in high["steps"])


def test_model_guideline_disagreement_is_called_out():
    out = r.build_maternal_recommendations(mctx(0, systolic_bp=165))
    assert out["disagreement"] and out["show_urgent_banner"]   # urgent regardless of the model saying Low


def test_fetal_classes():
    n = r.build_fetal_recommendations(fctx(0))
    assert n["tone"] == "green" and not n["show_urgent_banner"]
    s = r.build_fetal_recommendations(fctx(1, baseline=105))
    assert s["tone"] == "amber" and any("CTG" in x for x in s["steps"])
    p = r.build_fetal_recommendations(fctx(2))
    assert p["show_urgent_banner"] and any("obstetric" in x.lower() for x in p["steps"])
    assert not any(w in " ".join(p["steps"]).lower() for w in ("administer", "prescribe", "dose", "mg"))


def test_no_prescriptive_language_anywhere():
    text = " ".join(" ".join(r.build_maternal_recommendations(mctx(c))["steps"]) for c in range(3)).lower()
    for w in ("prescribe", "take aspirin", "magnesium", "insulin", "metformin", "labetalol"):
        assert w not in text


@pytest.mark.parametrize("shape", ["list", "3d", "2d", "1d"])
def test_shap_shapes(shape):
    names = ["Age", "SystolicBP", "BS", "HeartRate"]
    base = np.array([0.1, -0.5, 0.3, 0.0])
    sv = {"list": [np.zeros((1, 4)), np.zeros((1, 4)), base.reshape(1, 4)],
          "3d": np.stack([np.zeros((1, 4))] * 2 + [base.reshape(1, 4)], axis=-1),
          "2d": base.reshape(1, 4), "1d": base}[shape]
    c = r.shap_to_contributions(sv, names, 2, {"Age": 30}, top_n=3)
    assert [x["feature"] for x in c] == ["SystolicBP", "BS", "Age"] and c[0]["shap"] < 0 and c[2]["value"] == 30


def test_all_model_features_describable():
    for n in r.MATERNAL_FEATURE_NAMES + r.FETAL_FEATURE_NAMES:
        label, group = r.describe_feature(n)
        assert label and group in r.GROUPS, n


def test_charts_with_incomplete_data():
    empty = _visits_df([])
    for fn in (bp_chart, weight_chart, glucose_chart, hr_chart):
        assert fn(empty) is None
    one = _visits_df([{"id": 1, "visit_date": "2026-05-01", "ga_days": 100, "systolic": 150, "diastolic": 95, "glucose": None,
                       "glucose_type": None, "weight_kg": 60.0, "heart_rate": 105, "body_temp": None, "observations": "", "clinician_notes": ""}])
    assert bp_chart(one) is not None and bp_chart(one, "Date") is not None and weight_chart(one) is not None
    assert glucose_chart(one) is None and hr_chart(one) is not None


def test_timeline_and_schedule():
    edd = date(2027, 2, 1)
    today = edd - timedelta(days=280 - 20 * 7)  # 20w0d
    assert timeline_figure(edd, today, []) is not None
    assert len(suggested_schedule(edd, 0)) == 10 and len(suggested_schedule(edd, 2)) == 7
    ms = {m["title"]: m["status"] for m in milestones_with_status(edd, today)}
    assert ms["Dating scan window"] == "done" and ms["Anomaly scan window"] == "current" and ms["Full term"] == "upcoming"
    up = upcoming_appointments(edd, [], 0, today)
    assert up and all(a["appt_date"] >= today for a in up) and up == sorted(up, key=lambda a: a["appt_date"])
    far = timeline_figure(edd, edd + timedelta(days=50), [])   # past due - must not crash
    assert far is not None
