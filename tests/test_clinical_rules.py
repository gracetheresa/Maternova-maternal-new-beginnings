from utils import clinical_rules as cr


def ids(flags):
    return {f.rule_id for f in flags}


def test_normal_vitals_no_flags():
    assert cr.screen_maternal(age=28, sbp=118, dbp=76, glucose=4.8, glucose_type="fasting", temp=36.8, hr=78) == []


def test_bp_boundaries():
    assert ids(cr.screen_blood_pressure(139, 89)) == set()
    assert ids(cr.screen_blood_pressure(140, 80)) == {"BP_HYPERTENSION"}
    assert ids(cr.screen_blood_pressure(120, 90)) == {"BP_HYPERTENSION"}
    assert ids(cr.screen_blood_pressure(160, 100)) == {"BP_SEVERE"}
    assert ids(cr.screen_blood_pressure(150, 110)) == {"BP_SEVERE"}
    assert ids(cr.screen_blood_pressure(89, 55)) == {"BP_LOW"}


def test_glucose_depends_on_sample_type():
    assert ids(cr.screen_glucose(5.1, "fasting")) == {"GLU_FAST_GDM"}
    assert ids(cr.screen_glucose(5.1, "random")) == set()
    assert ids(cr.screen_glucose(7.0, "fasting")) == {"GLU_FAST_DM"}
    assert ids(cr.screen_glucose(11.1, "random")) == {"GLU_RANDOM_DM"}
    assert ids(cr.screen_glucose(8.0, None)) == {"GLU_CONTEXT"}
    assert ids(cr.screen_glucose(3.8)) == {"GLU_LOW"}
    assert cr.screen_glucose(None) == []


def test_temp_hr_age():
    assert ids(cr.screen_temperature(38.1)) == {"TEMP_HIGH"} and cr.screen_temperature(38.0) == []
    assert ids(cr.screen_temperature(35.9)) == {"TEMP_LOW"}
    assert ids(cr.screen_heart_rate(101)) == {"HR_HIGH"} and cr.screen_heart_rate(100) == []
    assert ids(cr.screen_age(19)) == {"AGE_TEEN"} and ids(cr.screen_age(35)) == {"AGE_AMA"} and cr.screen_age(30) == []


def test_missing_values_ignored():
    assert cr.screen_maternal() == []
    assert cr.screen_fetal() == []


def test_fetal_rules():
    assert ids(cr.screen_fetal(baseline=105)) == {"FHR_LOW"}
    assert ids(cr.screen_fetal(baseline=165)) == {"FHR_HIGH"}
    assert cr.screen_fetal(baseline=110) == [] and cr.screen_fetal(baseline=160) == []
    f = cr.screen_fetal(baseline=130, severe_decel=0.001, prolonged_decel=0.0)
    assert ids(f) == {"CTG_SEVERE"} and f[0].severity == cr.URGENT


def test_every_flag_cites_a_known_source():
    flags = (cr.screen_maternal(17, 170, 115, 12, "random", 39, 120) + cr.screen_maternal(36, 135, 85, 5.5, "fasting", 35.5, 50)
             + cr.screen_fetal(100, 0.1, 0.1) + cr.screen_glucose(2.0) + cr.screen_blood_pressure(80, 50))
    assert flags
    for f in flags:
        assert f.source_ids and all(s in cr.SOURCES for s in f.source_ids), f.rule_id


def test_danger_signs_always_urgent():
    fl = cr.screen_danger_signs(["bleeding", "vision", "bogus"])
    assert len(fl) == 2 and all(f.severity == cr.URGENT for f in fl)
    assert cr.screen_danger_signs([]) == []
