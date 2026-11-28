"""Guideline-based screening rules for Maternova.

IMPORTANT
---------
* These rules are *independent of the machine-learning models*.  They compare
  measurements with published reference values and are shown separately from
  model output in the UI.
* Every rule carries the source it is taken from.  No threshold is invented
  here.  Several guidelines require repeat measurement / clinical context, so
  a flag means "needs clinician attention", never "diagnosis".
* Rules are research-prototype defaults; local protocols take precedence and a
  clinician should verify them before any clinical deployment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

URGENT, REVIEW, INFO = "urgent", "review", "info"
SEVERITY_ORDER = {URGENT: 0, REVIEW: 1, INFO: 2}

# ── Source registry (cited by rule id) ───────────────────────────────────────
SOURCES = {
    "ACOG-PB222": "ACOG Practice Bulletin No. 222 (2020): Gestational Hypertension and Preeclampsia - "
                  "BP >=140 systolic or >=90 diastolic on two occasions is hypertension; >=160 / >=110 is the severe range.",
    "NICE-NG133": "NICE NG133 (2019, updated 2023): Hypertension in pregnancy - "
                  "severe hypertension is >=160 systolic or >=110 diastolic; hypertension is >=140 / >=90.",
    "WHO-GDM-2013": "WHO (2013): Diagnostic criteria and classification of hyperglycaemia first detected in pregnancy - "
                    "fasting plasma glucose 5.1-6.9 mmol/L = gestational diabetes; >=7.0 mmol/L or random >=11.1 mmol/L = diabetes in pregnancy.",
    "ACOG-PB190": "ACOG Practice Bulletin No. 190 (2018): Gestational Diabetes Mellitus - "
                  "50 g 1-hour glucose challenge screening cut-off 140 mg/dL (7.8 mmol/L).",
    "ADA-SOC": "American Diabetes Association Standards of Care - glucose <3.9 mmol/L (70 mg/dL) is level 1 hypoglycaemia.",
    "SIRS-1992": "Bone et al., Chest 1992 (ACCP/SCCM consensus) SIRS criteria: temperature >38 C or <36 C; "
                 "heart rate >90 bpm. Used as a screening trigger in obstetric sepsis early-warning tools.",
    "AHA-HR": "Conventional adult resting heart-rate range 60-100 bpm (American Heart Association); "
              "tachycardia >100 bpm, bradycardia <60 bpm.",
    "HYPOTENSION": "Conventional definition of hypotension, systolic BP <90 mmHg.",
    "ACOG-AMA": "ACOG Obstetric Care Consensus No. 11 (2022) / Committee Opinion 'Advanced Maternal Age': "
                "age >=35 at delivery is advanced maternal age.",
    "WHO-ADOL": "WHO Adolescent pregnancy fact sheet: adolescence is age 10-19 years.",
    "NICE-NG229": "NICE NG229 (2022): Fetal monitoring in labour - baseline FHR 110-160 bpm is reassuring; "
                  "baseline outside this range, or recorded decelerations, are non-reassuring features requiring clinical review.",
    "FIGO-2015": "FIGO consensus guidelines on intrapartum fetal monitoring: CTG interpretation (2015) - "
                 "normal baseline 110-160 bpm; prolonged and severe decelerations are abnormal features.",
    "WHO-PCPNC": "WHO Pregnancy, Childbirth, Postpartum and Newborn Care (PCPNC) guide - danger signs in pregnancy.",
    "CDC-HEAR-HER": "CDC 'Hear Her' urgent maternal warning signs (2023).",
    "NICE-NG201": "NICE NG201 (2021) Antenatal care - routine appointment schedule and scan windows.",
    "ACOG-CO579": "ACOG Committee Opinion No. 579 (2013): Definition of term pregnancy.",
    "ACOG-CO700": "ACOG Committee Opinion No. 700 (2017): Methods for estimating the due date.",
    "ACOG-CO797": "ACOG Committee Opinion No. 797 (2020): Prevention of Group B streptococcal early-onset disease (screen at 36 0/7-37 6/7 weeks).",
}


@dataclass
class Flag:
    rule_id: str
    label: str
    severity: str
    message: str
    source_ids: list = field(default_factory=list)
    measurement: str = ""

    @property
    def sources(self):
        return [SOURCES[s] for s in self.source_ids]


# ── Maternal vitals screening ────────────────────────────────────────────────
def screen_blood_pressure(sbp, dbp) -> list[Flag]:
    flags = []
    if sbp is None or dbp is None:
        return flags
    m = f"{sbp:g}/{dbp:g} mmHg"
    if sbp >= 160 or dbp >= 110:
        flags.append(Flag("BP_SEVERE", "Severe-range blood pressure", URGENT,
                          "Severe-range BP (>=160 systolic or >=110 diastolic). Guidelines advise urgent, "
                          "same-day clinical assessment.", ["ACOG-PB222", "NICE-NG133"], m))
    elif sbp >= 140 or dbp >= 90:
        flags.append(Flag("BP_HYPERTENSION", "Raised blood pressure", REVIEW,
                          "BP in the hypertensive range (>=140 systolic or >=90 diastolic). Guidelines require "
                          "confirmation by repeat measurement and clinical review.", ["ACOG-PB222", "NICE-NG133"], m))
    elif sbp < 90:
        flags.append(Flag("BP_LOW", "Low blood pressure", REVIEW,
                          "Systolic BP below 90 mmHg. Check the measurement and review for symptoms with a clinician.",
                          ["HYPOTENSION"], m))
    return flags


def screen_glucose(glucose, glucose_type=None) -> list[Flag]:
    """glucose in mmol/L. ``glucose_type``: 'fasting', 'random', 'post-meal / post-load' or None (unknown)."""
    if glucose is None:
        return []
    t = (glucose_type or "").lower()
    m = f"{glucose:g} mmol/L" + (f" ({t})" if t else "")
    flags = []
    if glucose < 3.9:
        flags.append(Flag("GLU_LOW", "Low blood glucose", REVIEW,
                          "Glucose below 3.9 mmol/L is hypoglycaemia. Needs clinical review.", ["ADA-SOC"], m))
    if t == "fasting":
        if glucose >= 7.0:
            flags.append(Flag("GLU_FAST_DM", "Fasting glucose in diabetes range", REVIEW,
                              "Fasting glucose >=7.0 mmol/L meets the WHO range for diabetes in pregnancy "
                              "(needs confirmation and clinical assessment).", ["WHO-GDM-2013"], m))
        elif glucose >= 5.1:
            flags.append(Flag("GLU_FAST_GDM", "Fasting glucose above gestational-diabetes threshold", REVIEW,
                              "Fasting glucose 5.1-6.9 mmol/L meets the WHO/IADPSG criterion for gestational diabetes "
                              "(formal diagnosis needs clinician confirmation).", ["WHO-GDM-2013"], m))
    if glucose >= 11.1:
        flags.append(Flag("GLU_RANDOM_DM", "Glucose >=11.1 mmol/L", REVIEW,
                          "Glucose >=11.1 mmol/L is in the WHO diabetes-in-pregnancy range for a random sample. "
                          "Prompt clinical assessment is advised.", ["WHO-GDM-2013"], m))
    elif glucose >= 7.8 and t != "fasting":
        flags.append(Flag("GLU_CONTEXT", "Glucose >=7.8 mmol/L - interpret by sample type", INFO,
                          "7.8 mmol/L is the ACOG 1-hour glucose-challenge screening cut-off, which applies only to a "
                          "post-load sample. Interpretation depends on when and how the sample was taken.", ["ACOG-PB190"], m))
    return flags


def screen_temperature(temp) -> list[Flag]:
    if temp is None:
        return []
    m = f"{temp:g} C"
    if temp > 38.0:
        return [Flag("TEMP_HIGH", "Fever", REVIEW,
                     "Temperature above 38.0 C is a screening trigger for infection / sepsis. Prompt clinical "
                     "assessment is advised, urgently if the person is unwell.", ["SIRS-1992"], m)]
    if temp < 36.0:
        return [Flag("TEMP_LOW", "Low body temperature", REVIEW,
                     "Temperature below 36.0 C is a screening trigger for infection / sepsis. Clinical review advised.",
                     ["SIRS-1992"], m)]
    return []


def screen_heart_rate(hr) -> list[Flag]:
    if hr is None:
        return []
    m = f"{hr:g} bpm"
    if hr > 100:
        return [Flag("HR_HIGH", "Resting heart rate above 100 bpm", REVIEW,
                     "Heart rate above 100 bpm (tachycardia). Causes include infection, anaemia, pain, anxiety or "
                     "cardiac conditions - clinical review advised.", ["AHA-HR"], m)]
    if hr < 60:
        return [Flag("HR_LOW", "Resting heart rate below 60 bpm", INFO,
                     "Heart rate below 60 bpm. May be normal for some people; interpret with symptoms.", ["AHA-HR"], m)]
    return []


def screen_age(age) -> list[Flag]:
    if age is None:
        return []
    if age < 20:
        return [Flag("AGE_TEEN", "Adolescent pregnancy", INFO,
                     "Pregnancy in adolescence (<20 years) is associated with higher obstetric risk; "
                     "additional antenatal support is usually offered.", ["WHO-ADOL"], f"{age:g} years")]
    if age >= 35:
        return [Flag("AGE_AMA", "Advanced maternal age", INFO,
                     "Age >=35 is classed as advanced maternal age; clinicians may offer additional "
                     "monitoring and counselling.", ["ACOG-AMA"], f"{age:g} years")]
    return []


def screen_maternal(age=None, sbp=None, dbp=None, glucose=None, glucose_type=None,
                    temp=None, hr=None) -> list[Flag]:
    flags = (screen_blood_pressure(sbp, dbp) + screen_glucose(glucose, glucose_type)
             + screen_temperature(temp) + screen_heart_rate(hr) + screen_age(age))
    return sorted(flags, key=lambda f: SEVERITY_ORDER[f.severity])


def is_abnormal(flag_list) -> bool:
    """Any REVIEW/URGENT flag (INFO flags are context only)."""
    return any(f.severity in (URGENT, REVIEW) for f in flag_list)


# ── Fetal CTG screening ──────────────────────────────────────────────────────
def screen_fetal(baseline=None, severe_decel=None, prolonged_decel=None) -> list[Flag]:
    flags = []
    if baseline is not None:
        if baseline < 110:
            flags.append(Flag("FHR_LOW", "Baseline FHR below 110 bpm", REVIEW,
                              "Baseline fetal heart rate below 110 bpm is outside the reassuring range and "
                              "needs clinical review.", ["NICE-NG229", "FIGO-2015"], f"{baseline:g} bpm"))
        elif baseline > 160:
            flags.append(Flag("FHR_HIGH", "Baseline FHR above 160 bpm", REVIEW,
                              "Baseline fetal heart rate above 160 bpm is outside the reassuring range and "
                              "needs clinical review.", ["NICE-NG229", "FIGO-2015"], f"{baseline:g} bpm"))
    if prolonged_decel is not None and prolonged_decel > 0:
        flags.append(Flag("CTG_PROLONGED", "Prolonged decelerations recorded", URGENT,
                          "Prolonged decelerations are an abnormal CTG feature and call for prompt review "
                          "by an obstetric professional.", ["NICE-NG229", "FIGO-2015"], f"{prolonged_decel:g} /s"))
    if severe_decel is not None and severe_decel > 0:
        flags.append(Flag("CTG_SEVERE", "Severe decelerations recorded", URGENT,
                          "Severe decelerations are an abnormal CTG feature and call for prompt review "
                          "by an obstetric professional.", ["NICE-NG229", "FIGO-2015"], f"{severe_decel:g} /s"))
    return sorted(flags, key=lambda f: SEVERITY_ORDER[f.severity])


# ── Danger-sign symptom checklist (guideline-based emergency screening) ──────
DANGER_SIGNS = [
    ("bleeding", "Vaginal bleeding"),
    ("headache", "Severe headache that does not go away"),
    ("vision", "Blurred vision, flashing lights or loss of vision"),
    ("seizure", "Seizure / convulsions or loss of consciousness"),
    ("abdominal", "Severe abdominal pain"),
    ("breathing", "Difficulty breathing or chest pain"),
    ("movements", "Reduced or absent baby movements"),
    ("fluid", "Fluid leaking from the vagina"),
    ("swelling", "Sudden swelling of the face or hands"),
    ("fever", "Fever with chills or feeling very unwell"),
    ("selfharm", "Thoughts of harming yourself or your baby"),
]
DANGER_SIGN_SOURCES = ["WHO-PCPNC", "CDC-HEAR-HER"]
URGENT_CARE_MESSAGE = (
    "One or more pregnancy danger signs were reported. Contact your local emergency number or go to the nearest "
    "hospital / obstetric emergency service now (for example 112 in India, 911 in the USA, 999 in the UK). "
    "Do not wait for an appointment and do not rely on the model output on this page."
)


def screen_danger_signs(selected_keys) -> list[Flag]:
    labels = dict(DANGER_SIGNS)
    return [Flag(f"SIGN_{k.upper()}", labels[k], URGENT, URGENT_CARE_MESSAGE, DANGER_SIGN_SOURCES)
            for k in selected_keys if k in labels]


# ── Reference lines used on trend charts ─────────────────────────────────────
CHART_REFERENCE = {
    "bp": {"sbp_hypertension": 140, "dbp_hypertension": 90, "sbp_severe": 160, "dbp_severe": 110, "source": "ACOG-PB222"},
    "hr": {"low": 60, "high": 100, "source": "AHA-HR"},
    "glucose": {"fasting_gdm": 5.1, "random_dm": 11.1, "low": 3.9, "source": "WHO-GDM-2013"},
}
