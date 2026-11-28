"""Clinical Recommendation Engine + dashboard.

Inputs  : the *actual* outputs of Maternova's maternal / fetal models (class, probabilities,
          SHAP values, entered measurements) stored in ``st.session_state`` by the prediction pages.
Outputs : rule-based, non-prescriptive guidance.  Two clearly separated layers:
          1. MODEL layer      - what the ML model predicted and why (SHAP).
          2. GUIDELINE layer  - published-threshold screening (utils.clinical_rules), independent of the model.
If the layers disagree, or a danger sign is reported, guideline screening wins and an urgent banner is shown.
"""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import clinical_rules as cr
from utils import ui_components as ui

MATERNAL_CLASSES = ["Low Risk", "Mid Risk", "High Risk"]
FETAL_CLASSES = ["Normal", "Suspect", "Pathological"]
MATERNAL_KEY, FETAL_KEY = "maternal_rec_context", "fetal_rec_context"

# Same order as the models' engineered feature vectors in app.py
MATERNAL_FEATURE_NAMES = [
    'Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate', 'PulsePressure', 'MeanArterialPressure',
    'BPRatio', 'Hypertension', 'Hypotension', 'ShockIndex', 'Tachycardia', 'Bradycardia', 'HighBS', 'VeryHighBS',
    'BS_HR_interaction', 'Age_BS_interaction', 'Fever', 'HighFever', 'Hypothermia', 'AgeGroup', 'TeenPregnancy',
    'ElderlyPregnancy', 'RiskSignalCount', 'BP_BS_Stress']
FETAL_FEATURE_NAMES = [
    'baseline value', 'accelerations', 'fetal_movement', 'uterine_contractions', 'light_decelerations',
    'severe_decelerations', 'prolongued_decelerations', 'abnormal_short_term_variability',
    'mean_value_of_short_term_variability', 'percentage_of_time_with_abnormal_long_term_variability',
    'mean_value_of_long_term_variability', 'histogram_width', 'histogram_min', 'histogram_max',
    'histogram_number_of_peaks', 'histogram_number_of_zeroes', 'histogram_mode', 'histogram_mean',
    'histogram_median', 'histogram_variance', 'histogram_tendency', 'TotalDecelerations', 'SevereDecelFlag',
    'ProlongedDecelFlag', 'DecelerationRatio', 'VariabilityRatio', 'LongTermVariabilityHigh', 'VariabilityStress',
    'TachycardiaFlag', 'BradycardiaFlag', 'AccelDecelRatio', 'AccelFlag', 'HistogramSkewness',
    'HistogramModeOffset', 'HistogramSymmetry', 'FetalRiskScore', 'ContractionAccelResponse',
    'ContractionDecelResponse', 'MovementAccelRatio']

# ── Plain-language descriptions of model features ────────────────────────────
# group -> (what it reflects, neutral follow-up).  No treatment is ever suggested.
GROUPS = {
    "bp": ("blood pressure", "Have blood pressure re-measured and reviewed by a clinician."),
    "glucose": ("blood glucose", "Discuss glucose results (and how/when the sample was taken) with a clinician."),
    "temp": ("body temperature", "Re-check temperature and have any fever assessed by a clinician."),
    "hr": ("heart rate", "Re-check resting heart rate and review with a clinician."),
    "age": ("maternal age", "Age is a fixed risk factor - ask the care team whether additional antenatal monitoring is advised."),
    "combined": ("a combination of vital signs", "Review the combined vital-sign picture with a clinician."),
    "fhr": ("fetal heart-rate baseline", "Ask an obstetric professional to review the baseline fetal heart rate on the CTG."),
    "accel": ("fetal heart-rate accelerations", "Ask a clinician to review the CTG for accelerations (reactivity)."),
    "decel": ("decelerations", "Ask an obstetric professional to review the decelerations on the CTG trace."),
    "var": ("heart-rate variability", "Ask a clinician to review variability on the CTG."),
    "hist": ("the shape of the heart-rate histogram", "Include the histogram pattern in the clinician's CTG review."),
    "move": ("fetal movement", "Discuss fetal movement pattern with the care team; report reduced movements promptly."),
    "contr": ("uterine contractions", "Interpret decelerations alongside the contraction pattern during clinical review."),
    "score": ("a composite of several CTG features", "Have the whole CTG reviewed by a clinician."),
}
_EXACT = {
    "Age": "age", "SystolicBP": "bp", "DiastolicBP": "bp", "PulsePressure": "bp", "MeanArterialPressure": "bp",
    "BPRatio": "bp", "Hypertension": "bp", "Hypotension": "bp", "BS": "glucose", "HighBS": "glucose",
    "VeryHighBS": "glucose", "BodyTemp": "temp", "Fever": "temp", "HighFever": "temp", "Hypothermia": "temp",
    "HeartRate": "hr", "Tachycardia": "hr", "Bradycardia": "hr", "ShockIndex": "combined",
    "BS_HR_interaction": "combined", "Age_BS_interaction": "combined", "BP_BS_Stress": "combined",
    "RiskSignalCount": "combined", "AgeGroup": "age", "TeenPregnancy": "age", "ElderlyPregnancy": "age",
}
_FETAL_RULES = [  # (substring, group) first match wins
    ("baseline", "fhr"), ("tachycardia", "fhr"), ("bradycardia", "fhr"), ("accel", "accel"), ("decel", "decel"),
    ("variab", "var"), ("histogram", "hist"), ("movement", "move"), ("contraction", "contr"),
    ("riskscore", "score")]
_LABELS = {"BS": "Blood glucose", "SystolicBP": "Systolic BP", "DiastolicBP": "Diastolic BP", "BodyTemp": "Body temperature",
           "HeartRate": "Heart rate", "BPRatio": "Systolic/diastolic ratio", "BS_HR_interaction": "Glucose x heart rate",
           "Age_BS_interaction": "Age x glucose", "BP_BS_Stress": "BP x glucose stress", "RiskSignalCount": "Number of risk signals"}


def describe_feature(name: str):
    """-> (friendly label, group key)."""
    if name in _EXACT:
        label = _LABELS.get(name) or "".join(" " + c if c.isupper() and i else c for i, c in enumerate(name)).strip()
        return label, _EXACT[name]
    low = name.lower().replace("_", "")
    group = next((g for sub, g in _FETAL_RULES if sub in low), "hist")
    if "_" in name or " " in name:
        text = name.replace("_", " ").replace("prolongued", "prolonged")
    else:  # CamelCase engineered features, e.g. AccelDecelRatio
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("Accel Decel", "Acceleration/Deceleration")
        text = text.replace("Decel ", "Deceleration ").replace("Accel ", "Acceleration ")
    return text[:1].upper() + text[1:].lower().replace("ctg", "CTG").replace("fhr", "FHR"), group


# ── SHAP -> structured contributions ─────────────────────────────────────────
def shap_to_contributions(shap_vals, feature_names, class_idx, feature_values=None, top_n=8):
    """Normalise every SHAP output shape used in app.py to a ranked list of dicts."""
    if isinstance(shap_vals, list):
        vals = np.array(shap_vals[class_idx]).flatten()
    else:
        arr = np.asarray(shap_vals)
        vals = arr[0, :, class_idx] if arr.ndim == 3 else (arr[0] if arr.ndim == 2 else arr)
    vals = np.asarray(vals, dtype=float).flatten()[:len(feature_names)]
    order = np.argsort(-np.abs(vals))[:top_n]
    out = []
    for i in order:
        label, group = describe_feature(feature_names[i])
        out.append({"feature": feature_names[i], "label": label, "group": group, "shap": float(vals[i]),
                    "value": None if feature_values is None else feature_values.get(feature_names[i])})
    return out


def make_context(kind, class_idx, probabilities, inputs, contributions=None, source="Prediction page"):
    classes = MATERNAL_CLASSES if kind == "maternal" else FETAL_CLASSES
    probs = [float(p) for p in probabilities]
    return {"kind": kind, "class_index": int(class_idx), "classification": classes[int(class_idx)],
            "confidence": max(probs) * 100, "probabilities": dict(zip(classes, probs)), "inputs": inputs,
            "contributions": contributions, "source": source,
            "timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")}


# ── Recommendation builders ──────────────────────────────────────────────────
FOLLOW_UP = {  # guideline flag id -> follow-up (never a treatment)
    "BP_SEVERE": "Arrange urgent, same-day assessment by a clinician; do not wait for a routine visit.",
    "BP_HYPERTENSION": "Repeat the BP measurement after resting and have it reviewed by a clinician, including any symptoms.",
    "BP_LOW": "Re-check the measurement and have it reviewed by a clinician, especially if there is dizziness or fainting.",
    "GLU_LOW": "Have the low reading reviewed by a clinician promptly.",
    "GLU_FAST_DM": "Ask a clinician to confirm and assess the glucose result.",
    "GLU_FAST_GDM": "Ask a clinician about confirmatory glucose testing and follow-up.",
    "GLU_RANDOM_DM": "Arrange prompt clinical assessment of the glucose result.",
    "GLU_CONTEXT": "Tell the clinician when and how the sample was taken so it can be interpreted correctly.",
    "TEMP_HIGH": "Arrange prompt clinical assessment for fever (urgent if unwell).",
    "TEMP_LOW": "Re-check temperature and arrange clinical review.",
    "HR_HIGH": "Re-check resting heart rate and arrange clinical review.",
    "HR_LOW": "Mention this to the clinician at the next review, sooner if symptomatic.",
    "AGE_TEEN": "Ask the care team about additional antenatal support.",
    "AGE_AMA": "Ask the care team whether additional monitoring or counselling is advised.",
    "FHR_LOW": "Ask an obstetric professional to review the CTG promptly.",
    "FHR_HIGH": "Ask an obstetric professional to review the CTG promptly.",
    "CTG_PROLONGED": "Request immediate review of the CTG by an obstetric professional.",
    "CTG_SEVERE": "Request immediate review of the CTG by an obstetric professional.",
}

_MATERNAL_BASE = {
    0: ("green", "✅", "Low model-predicted risk",
        ["Continue routine antenatal care.",
         "Maintain a balanced diet and appropriate physical activity, as advised by your care team.",
         "Attend all scheduled antenatal check-ups.",
         "Keep monitoring blood pressure and other relevant parameters at the recommended frequency."]),
    1: ("amber", "⚠️", "Mid model-predicted risk",
        ["Arrange a timely clinical review.",
         "Monitor blood pressure and blood glucose regularly.",
         "Share any abnormal measurements (highlighted below) with your clinician.",
         "Agree a follow-up plan with your clinician in line with the guidelines they use."]),
    2: ("red", "🚨", "High model-predicted risk",
        ["Seek prompt medical assessment.",
         "Arrange clinician-supervised monitoring of the parameters highlighted below.",
         "Take this result - and the factors listed below - to the assessing clinician."]),
}
_FETAL_BASE = {
    0: ("green", "✅", "Normal CTG classification",
        ["Continue routine antenatal monitoring as advised by your healthcare professional."]),
    1: ("amber", "⚠️", "Suspect CTG classification",
        ["Have the CTG findings reviewed clinically.",
         "Ask the clinician to consider the contributing parameters listed below.",
         "Further assessment by a qualified clinician is advised."]),
    2: ("red", "🚨", "Pathological CTG classification",
        ["Immediate review by an obstetric professional is recommended.",
         "Bring the CTG trace and this summary to that review.",
         "Maternova does not provide treatment instructions - management decisions rest with the clinician."]),
}


def _explain(ctx, flags, target_word):
    """Plain-language 'why does this need attention' paragraph from SHAP + flags."""
    parts = []
    ups = [c for c in (ctx.get("contributions") or []) if c["shap"] > 0][:3]
    if ups:
        names = ", ".join(f"{c['label'].lower()}" for c in ups)
        parts.append(f"The model's {target_word} prediction was driven most by: {names}.")
    bad = [f for f in flags if f.severity in (cr.URGENT, cr.REVIEW)]
    if bad:
        parts.append("Guideline screening separately flagged: " + "; ".join(f.label.lower() + f" ({f.measurement})" for f in bad) + ".")
    if not parts:
        parts.append("No single measurement stood out; the prediction reflects the combined pattern of inputs.")
    return " ".join(parts)


def _build(ctx, flags, base, target_word, notice_class):
    tone, icon, headline, steps = base[ctx["class_index"]]
    steps = list(steps)
    for f in flags:
        if f.severity != cr.INFO and FOLLOW_UP.get(f.rule_id):
            steps.append(f"{f.label}: {FOLLOW_UP[f.rule_id]}")
    seen = set()
    for c in ctx.get("contributions") or []:
        if c["shap"] > 0 and c["group"] not in seen and len(seen) < 3:
            seen.add(c["group"])
            steps.append(f"Because {GROUPS[c['group']][0]} contributed to this prediction: {GROUPS[c['group']][1]}")
    urgent = [f for f in flags if f.severity == cr.URGENT]
    disagreement = None
    if ctx["class_index"] == 0 and any(f.severity in (cr.URGENT, cr.REVIEW) for f in flags):
        disagreement = (f"The model predicted '{ctx['classification']}', but guideline screening flagged "
                        "measurements that need attention. Do not be reassured by the model output - follow the "
                        "guideline flags and clinician judgement.")
    return {"tone": tone, "icon": icon, "headline": headline, "steps": steps, "flags": flags,
            "explanation": _explain(ctx, flags, target_word), "urgent": urgent, "disagreement": disagreement,
            "show_urgent_banner": bool(urgent) or ctx["class_index"] == 2 and notice_class}


def build_maternal_recommendations(ctx) -> dict:
    i = ctx["inputs"]
    flags = cr.screen_maternal(age=i.get("age"), sbp=i.get("systolic_bp"), dbp=i.get("diastolic_bp"),
                               glucose=i.get("glucose"), glucose_type=i.get("glucose_type"),
                               temp=i.get("body_temp"), hr=i.get("heart_rate"))
    out = _build(ctx, flags, _MATERNAL_BASE, "risk", notice_class=False)
    out["show_urgent_banner"] = bool(out["urgent"])
    return out


def build_fetal_recommendations(ctx) -> dict:
    i = ctx["inputs"]
    flags = cr.screen_fetal(baseline=i.get("baseline"), severe_decel=i.get("severe_decel"),
                            prolonged_decel=i.get("prolonged_decel"))
    out = _build(ctx, flags, _FETAL_BASE, "classification", notice_class=True)
    out["show_urgent_banner"] = ctx["class_index"] == 2 or bool(out["urgent"])
    return out


# ── Rendering ────────────────────────────────────────────────────────────────
def _contribution_chart(contribs, class_name):
    df = pd.DataFrame(contribs).sort_values("shap")
    colors = ["#EC4899" if v > 0 else "#3B82F6" for v in df["shap"]]
    fig = go.Figure(go.Bar(
        x=df["shap"], y=df["label"], orientation="h", marker_color=colors,
        text=[f"{v:+.3f}" for v in df["shap"]], textposition="outside",
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#9CA3AF", line_width=1.5)
    fig.update_layout(height=max(260, 38 * len(df) + 80), plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=60, t=10, b=10), font=dict(family="DM Sans, sans-serif"),
                      xaxis=dict(title=f"← lowers support for '{class_name}' | raises support →", gridcolor="#F3F4F6", zeroline=False),
                      yaxis=dict(automargin=True))
    return fig


def _fmt_value(v):
    if v is None:
        return "-"
    return f"{v:.3g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


def _render_dashboard(ctx, rec, measurement_rows):
    tone = rec["tone"]
    if rec["show_urgent_banner"]:
        title = "Urgent clinical assessment recommended"
        body = ("Guideline screening and/or the model classification call for prompt review by a qualified clinician. "
                "This is a screening alert, not a diagnosis.")
        if ctx["kind"] == "fetal" and ctx["class_index"] == 2:
            body = ("The model classified this CTG as Pathological. Immediate review by an obstetric professional is "
                    "recommended. This is a screening alert, not a diagnosis, and no treatment instructions are given here.")
        ui.urgent_banner(title, body)

    # 1 · Prediction summary
    ui.section("1 · Prediction summary", f"Model output recorded {ctx['timestamp']} from: {ctx['source']}")
    ui.tiles([("Model classification", ctx["classification"], "Model-generated, not a diagnosis", tone),
              ("Model confidence", f"{ctx['confidence']:.1f}%", "Highest class probability", "pink"),
              ("Guideline flags", str(sum(f.severity != cr.INFO for f in rec["flags"])),
               "Independent of the model", "red" if rec["urgent"] else ("amber" if any(f.severity == cr.REVIEW for f in rec["flags"]) else "green"))], per_row=3)
    ui.tiles([(cls, f"{prob * 100:.1f}%", "predicted class" if cls == ctx["classification"] else "probability",
               tone if cls == ctx["classification"] else "grey") for cls, prob in ctx["probabilities"].items()], per_row=3)
    with st.expander("Measurements used"):
        ui.key_value_rows(measurement_rows)

    # 2 · Risk classification
    ui.section("2 · Risk classification")
    ui.callout(f"{rec['headline']} - {ctx['classification']}", rec["explanation"], tone=tone, icon=rec["icon"])
    if rec["disagreement"]:
        ui.callout("Model and guideline screening disagree", rec["disagreement"], tone="red", icon="⚖️")

    # 3 · Contributing factors
    ui.section("3 · Important contributing factors",
               "SHAP shows how each input moved the model toward or away from its prediction. It explains the model, not the patient's physiology.")
    contribs = ctx.get("contributions")
    if contribs:
        st.plotly_chart(_contribution_chart(contribs, ctx["classification"]), use_container_width=True, key=f"rec_contrib_{ctx['kind']}")
        table = pd.DataFrame([{
            "Factor": c["label"], "Value": _fmt_value(c["value"]),
            "Effect on model": "▲ Increased support for this prediction" if c["shap"] > 0 else "▼ Decreased support for this prediction",
            "What it reflects": GROUPS[c["group"]][0].capitalize(),
            "Suggested follow-up": GROUPS[c["group"]][1] if c["shap"] > 0 else "No action indicated by this factor.",
        } for c in contribs])
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        ui.callout("SHAP explanation not available", "The explanation could not be computed for this prediction. "
                   "Guideline screening below does not depend on it.", tone="grey", icon="ℹ️")

    # 4 · Next steps
    ui.section("4 · Recommended next steps")
    ui.steps(rec["steps"])

    # 5 · Warnings
    ui.section("5 · Clinical warning messages", "Guideline-based screening: compares measurements with published thresholds, independent of the ML model.")
    if not rec["flags"]:
        ui.callout("No guideline flags", "None of the entered measurements crossed a documented screening threshold. "
                   "This does not exclude a problem - routine care and clinical judgement still apply.", tone="green", icon="✅")
    for f in rec["flags"]:
        ui.callout(f"{f.label} ({f.measurement}) - {ui.SEVERITY_LABEL[f.severity]}", f.message,
                   tone=ui.SEVERITY_TONE[f.severity], icon=ui.SEVERITY_ICON[f.severity],
                   source="; ".join(f.source_ids))
    ui.disclaimer()


def _maternal_rows(ctx):
    i = ctx["inputs"]
    rows = [("Age", f"{i.get('age')} years"), ("Blood pressure", f"{i.get('systolic_bp')}/{i.get('diastolic_bp')} mmHg"),
            ("Blood glucose", f"{i.get('glucose')} mmol/L" + (f" ({i['glucose_type']})" if i.get("glucose_type") else " (sample type not specified)")),
            ("Body temperature", f"{i.get('body_temp')} °C"), ("Heart rate", f"{i.get('heart_rate')} bpm")]
    return rows


def _fetal_rows(ctx):
    i = ctx["inputs"]
    return [("Baseline FHR", f"{i.get('baseline')} bpm"), ("Severe decelerations", f"{i.get('severe_decel')} /s"),
            ("Prolonged decelerations", f"{i.get('prolonged_decel')} /s")]


def _danger_sign_panel():
    with st.expander("🚨 Pregnancy danger-sign check (guideline-based - works without any model result)", expanded=False):
        st.caption("Tick any symptom that is currently present. This check is independent of the ML models.")
        selected = []
        cols = st.columns(2)
        for n, (key, label) in enumerate(cr.DANGER_SIGNS):
            if cols[n % 2].checkbox(label, key=f"danger_{key}"):
                selected.append(key)
        flags = cr.screen_danger_signs(selected)
        if flags:
            ui.urgent_banner("Seek urgent care now", cr.URGENT_CARE_MESSAGE)
            st.caption("Source: " + "; ".join(cr.DANGER_SIGN_SOURCES))
        return flags


def render_clinical_recommendations_page():
    ui.inject_css()
    ui.hero("Clinical Recommendations", "Explainable, rule-based next-step guidance built on Maternova's maternal and fetal model outputs.",
            ["Research prototype", "Model output ≠ diagnosis", "Guideline screening shown separately"])
    _danger_sign_panel()  # guideline-based; shows its own urgent banner and overrides any model output

    tab_m, tab_f, tab_src = st.tabs(["🤱 Maternal recommendations", "👶 Fetal recommendations", "📚 Rule sources"])
    with tab_m:
        ctx = st.session_state.get(MATERNAL_KEY)
        if not ctx:
            ui.callout("No maternal prediction yet",
                       "Run a prediction on the Maternal Risk page - or assess a recorded visit from Pregnancy Progress - "
                       "and the recommendations will appear here automatically.", tone="pink", icon="🤱")
        else:
            _render_dashboard(ctx, build_maternal_recommendations(ctx), _maternal_rows(ctx))
    with tab_f:
        ctx = st.session_state.get(FETAL_KEY)
        if not ctx:
            ui.callout("No fetal classification yet",
                       "Run a classification on the Fetal Health page and the recommendations will appear here automatically.",
                       tone="pink", icon="👶")
        else:
            _render_dashboard(ctx, build_fetal_recommendations(ctx), _fetal_rows(ctx))
    with tab_src:
        ui.section("Documented clinical references", "Every guideline-based rule in Maternova cites one or more of these sources. "
                   "Thresholds are screening aids and must be verified against local protocols before any clinical use.")
        used = {}
        for fn_flags in (cr.screen_maternal(35, 170, 115, 12, "random", 39, 120) + cr.screen_maternal(18, 135, 85, 5.5, "fasting", 36.5, 50)
                         + cr.screen_fetal(100, 0.001, 0.001) + cr.screen_glucose(2.5) + cr.screen_blood_pressure(85, 55)):
            used.setdefault(fn_flags.rule_id, fn_flags)
        rows = [{"Rule": f.label, "Rule ID": f.rule_id, "Severity": ui.SEVERITY_LABEL[f.severity], "Sources": ", ".join(f.source_ids)}
                for f in used.values()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        for sid, text in cr.SOURCES.items():
            st.markdown(f"**{sid}** - {text}")
