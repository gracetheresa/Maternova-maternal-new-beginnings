"""Pregnancy Progress Monitoring page: workspace gate, profile, dashboard, timeline, visits, trends, data."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.db_manager import DatabaseError, DatabaseManager, owner_hash
from modules import clinical_recommendations as rec
from modules.pregnancy_timeline import milestones_with_status, timeline_figure, upcoming_appointments
from utils import clinical_rules as cr
from utils import gestational_calculator as gc
from utils import ui_components as ui
from utils import validators as v

PINK, DEEP, BLUE, GREY, RED = "#EC4899", "#9D174D", "#3B82F6", "#9CA3AF", "#E11D48"
OWNER_KEY, PATIENT_KEY, FLASH_KEY = "pp_owner", "pp_patient_id", "pp_flash"


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


def _flash(msg, kind="success"):
    st.session_state[FLASH_KEY] = (kind, msg)


def _show_flash():
    f = st.session_state.pop(FLASH_KEY, None)
    if f:
        getattr(st, f[0])(f[1])


def _errors(errs):
    for e in errs:
        st.error(e)


# ── workspace gate ───────────────────────────────────────────────────────────
def _gate() -> str | None:
    owner = st.session_state.get(OWNER_KEY)
    if owner:
        return owner
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        ui.section("Open your private workspace", "Records are stored per workspace key. Without the key, nobody can see them.")
        with st.form("pp_gate"):
            key = st.text_input("Workspace key", type="password", help="Any phrase of 8+ characters. It cannot be recovered if lost.")
            go_ = st.form_submit_button("🔓 Open workspace")
        if go_:
            err = v.validate_workspace_key(key)
            if err:
                st.error(err)
            else:
                st.session_state[OWNER_KEY] = owner_hash(key)
                st.rerun()
    with c2:
        ui.callout("How privacy works here",
                   "Only a one-way hash of your key is used to separate workspaces; the key itself is never stored. "
                   "A new key simply opens a new, empty workspace. Use pseudonymous identifiers instead of real names.",
                   tone="pink", icon="🔐")
        ui.callout("Persistence limitation",
                   "On Streamlit Community Cloud local storage is temporary and can be erased on redeploy or restart. "
                   "Download a backup from the Data tab regularly.", tone="amber", icon="💾")
    return None


# ── patient forms ────────────────────────────────────────────────────────────
def _patient_form(db, owner, existing: dict | None = None):
    today = gc.get_today()
    ex = existing or {}
    method = st.radio("Dating method", v.EDD_SOURCES, horizontal=True,
                      index=v.EDD_SOURCES.index(ex.get("edd_source", v.EDD_SOURCES[0])), key=f"dm_{ex.get('patient_id', 'new')}",
                      help="Standard dating uses LMP + 280 days. If a clinician re-dated the pregnancy by ultrasound, "
                           "choose 'Ultrasound-dated' and enter that EDD - ultrasound dating may be more accurate when clinically established.")
    with st.form(f"patient_form_{ex.get('patient_id', 'new')}"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Name or pseudonymous identifier", value=ex.get("display_name", ""), max_chars=v.MAX_NAME)
        age = c2.number_input("Age (years)", 10, 60, int(ex.get("age", 28)))
        lo, hi = date(2015, 1, 1), today + timedelta(days=330)
        c3, c4 = st.columns(2)
        lmp = c3.date_input("Last menstrual period (LMP)", value=date.fromisoformat(ex["lmp"]) if ex.get("lmp") else today - timedelta(days=70),
                            min_value=lo, max_value=hi, disabled=method != v.EDD_SOURCES[0])
        edd = c4.date_input("Ultrasound-dated EDD", value=date.fromisoformat(ex["edd"]) if ex.get("edd") else today + timedelta(days=210),
                            min_value=lo, max_value=hi, disabled=method != v.EDD_SOURCES[1])
        c5, c6 = st.columns(2)
        gravida = c5.number_input("Gravida (pregnancies incl. this one)", 1, 25, int(ex.get("gravida") or 1))
        para = c6.number_input("Para (previous births ≥ 20 weeks)", 0, 25, int(ex.get("para") or 0))
        mh = st.text_area("Relevant medical history", value=ex.get("medical_history", ""), max_chars=v.MAX_TEXT)
        ph = st.text_area("Relevant pregnancy history", value=ex.get("pregnancy_history", ""), max_chars=v.MAX_TEXT)
        ok = st.form_submit_button("💾 Save profile" if existing else "➕ Create pregnancy profile")
    if ok:
        clean, errs = v.validate_patient({"display_name": name, "age": age, "lmp": lmp, "edd": edd, "edd_source": method,
                                          "gravida": gravida, "para": para, "medical_history": mh, "pregnancy_history": ph}, today)
        if errs:
            _errors(errs)
            return
        try:
            if existing:
                db.update_patient(owner, ex["patient_id"], clean)
                _flash("Profile updated.")
            else:
                pid = db.create_patient(owner, clean)
                st.session_state[PATIENT_KEY] = pid
                _flash(f"Profile created. Patient ID: {pid}")
            st.rerun()
        except DatabaseError as e:
            st.error(str(e))


# ── trend charts ─────────────────────────────────────────────────────────────
def _x_axis(df, mode):
    return (df["ga_days"] / 7, "Gestational age (weeks)") if mode == "Gestational week" else (pd.to_datetime(df["visit_date"]), "Visit date")


def _base_layout(fig, title, ytitle, xtitle):
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=DEEP), x=0), height=330, plot_bgcolor="white",
                      paper_bgcolor="white", margin=dict(l=10, r=10, t=44, b=10), font=dict(family="DM Sans, sans-serif"),
                      xaxis=dict(title=xtitle, gridcolor="#F3F4F6"), yaxis=dict(title=ytitle, gridcolor="#F3F4F6"),
                      legend=dict(orientation="h", y=-0.25))
    return fig


def _empty_msg(what):
    ui.callout(f"No {what} data yet", "Add antenatal visits to see this trend.", tone="grey", icon="📈")


def bp_chart(df, mode="Gestational week"):
    d = df.dropna(subset=["systolic", "diastolic"])
    if d.empty:
        return None
    x, xt = _x_axis(d, mode)
    abn = [cr.is_abnormal(cr.screen_blood_pressure(s, dd)) for s, dd in zip(d.systolic, d.diastolic)]
    fig = go.Figure()
    for col, name, color in (("systolic", "Systolic", DEEP), ("diastolic", "Diastolic", BLUE)):
        fig.add_trace(go.Scatter(x=x, y=d[col], mode="lines+markers", name=name, line=dict(color=color, width=2.5),
                                 marker=dict(size=8, color=[RED if a else color for a in abn],
                                             symbol=["diamond" if a else "circle" for a in abn], line=dict(color="white", width=1)),
                                 hovertemplate=f"{name}: %{{y}} mmHg<extra></extra>"))
    ref = cr.CHART_REFERENCE["bp"]
    fig.add_hline(y=ref["sbp_hypertension"], line_dash="dot", line_color=RED, annotation_text="Systolic 140 (ACOG/NICE)", annotation_position="top left")
    fig.add_hline(y=ref["dbp_hypertension"], line_dash="dot", line_color="#F59E0B", annotation_text="Diastolic 90 (ACOG/NICE)", annotation_position="bottom left")
    return _base_layout(fig, "Blood pressure (red diamonds = outside ACOG/NICE range)", "mmHg", xt)


def weight_chart(df, mode="Gestational week"):
    d = df.dropna(subset=["weight_kg"])
    if d.empty:
        return None
    x, xt = _x_axis(d, mode)
    fig = go.Figure(go.Scatter(x=x, y=d.weight_kg, mode="lines+markers", name="Weight", line=dict(color=PINK, width=2.5),
                               marker=dict(size=8, line=dict(color="white", width=1)), hovertemplate="%{y:.1f} kg<extra></extra>"))
    return _base_layout(fig, "Maternal weight (no abnormal flags - ranges depend on pre-pregnancy BMI)", "kg", xt)


def glucose_chart(df, mode="Gestational week"):
    d = df.dropna(subset=["glucose"])
    if d.empty:
        return None
    x, xt = _x_axis(d, mode)
    abn = [cr.is_abnormal(cr.screen_glucose(g, t)) for g, t in zip(d.glucose, d.glucose_type)]
    fig = go.Figure(go.Scatter(
        x=x, y=d.glucose, mode="lines+markers", name="Glucose", line=dict(color=DEEP, width=2.5),
        marker=dict(size=9, color=[RED if a else PINK for a in abn], symbol=["diamond" if a else "circle" for a in abn],
                    line=dict(color="white", width=1)),
        customdata=d.glucose_type, hovertemplate="%{y:.1f} mmol/L (%{customdata})<extra></extra>"))
    ref = cr.CHART_REFERENCE["glucose"]
    fig.add_hline(y=ref["fasting_gdm"], line_dash="dot", line_color="#F59E0B", annotation_text="Fasting 5.1 (WHO 2013)", annotation_position="bottom right")
    fig.add_hline(y=ref["random_dm"], line_dash="dot", line_color=RED, annotation_text="11.1 (WHO 2013)", annotation_position="top left")
    return _base_layout(fig, "Blood glucose (fasting 5.1 line applies to fasting samples only)", "mmol/L", xt)


def hr_chart(df, mode="Gestational week"):
    d = df.dropna(subset=["heart_rate"])
    if d.empty:
        return None
    x, xt = _x_axis(d, mode)
    abn = [cr.is_abnormal(cr.screen_heart_rate(h)) for h in d.heart_rate]
    fig = go.Figure()
    ref = cr.CHART_REFERENCE["hr"]
    fig.add_hrect(y0=ref["low"], y1=ref["high"], fillcolor="#ECFDF5", opacity=0.9, line_width=0, layer="below",
                  annotation_text="60-100 bpm usual resting range (AHA)", annotation_position="bottom right")
    fig.add_trace(go.Scatter(x=x, y=d.heart_rate, mode="lines+markers", name="Heart rate", line=dict(color=DEEP, width=2.5),
                             marker=dict(size=8, color=[RED if a else PINK for a in abn], symbol=["diamond" if a else "circle" for a in abn],
                                         line=dict(color="white", width=1)), hovertemplate="%{y} bpm<extra></extra>"))
    return _base_layout(fig, "Heart rate", "bpm", xt)


# ── data helpers ─────────────────────────────────────────────────────────────
def _visits_df(visits):
    cols = ["id", "visit_date", "ga_days", "systolic", "diastolic", "glucose", "glucose_type", "weight_kg", "heart_rate",
            "body_temp", "observations", "clinician_notes"]
    return pd.DataFrame(visits, columns=cols) if visits else pd.DataFrame(columns=cols)


def visit_flags(vr: dict):
    return cr.screen_maternal(sbp=vr["systolic"], dbp=vr["diastolic"], glucose=vr.get("glucose"),
                              glucose_type=vr.get("glucose_type"), temp=vr.get("body_temp"), hr=vr["heart_rate"])


# ── tabs ─────────────────────────────────────────────────────────────────────
def _tab_dashboard(db, owner, p, visits, appts, today, predictor):
    edd = date.fromisoformat(p["edd"])
    ga = gc.gestational_age(edd, today)
    days_left = gc.days_until_edd(edd, today)
    tri = ga.trimester
    ui.hero(f"{p['display_name']}", f"Patient ID {p['patient_id']} · Age {p['age']}",
            [f"{ga.text} · {gc.TRIMESTER_LABELS[tri]}", f"EDD {edd:%d %b %Y}", gc.term_category(ga.total_days)])
    ui.progress_bar(gc.progress_fraction(ga.total_days), "Pregnancy progress")
    st.caption(f"{gc.progress_fraction(ga.total_days) * 100:.0f}% of the 40-week course · "
               f"{'Dated from ' + p['edd_source']}. Ultrasound-based dating may be more appropriate when clinically established.")
    if ga.total_days < 0 or ga.total_days > 44 * 7:
        st.warning("The dates on this profile give an unusual gestational age. Please review the profile.")

    last = visits[-1] if visits else None
    ui.tiles([
        ("Gestational age", ga.text, f"{ga.total_days} days", "pink"),
        ("Trimester", gc.TRIMESTER_LABELS[tri].split()[0], gc.TRIMESTER_RANGES[tri], "pink"),
        ("Estimated delivery", f"{edd:%d %b %Y}", p["edd_source"], "pink"),
        ("Days to EDD", f"{days_left}" if days_left >= 0 else f"{-days_left} past", "days remaining" if days_left >= 0 else "days beyond EDD", "amber" if days_left < 0 else "pink"),
    ])
    ui.tiles([("Antenatal visits", str(len(visits)), f"Last: {last['visit_date']}" if last else "None recorded", "pink")]
             + ([
                 ("Blood pressure", f"{last['systolic']}/{last['diastolic']}", "mmHg", _tone(cr.screen_blood_pressure(last['systolic'], last['diastolic']))),
                 ("Weight", f"{last['weight_kg']:.1f} kg", "latest", "pink"),
                 ("Heart rate", f"{last['heart_rate']} bpm", "latest", _tone(cr.screen_heart_rate(last['heart_rate']))),
             ] if last else []) + ([("Glucose", f"{last['glucose']:.1f}", f"mmol/L ({last['glucose_type']})", _tone(cr.screen_glucose(last['glucose'], last['glucose_type'])))]
                                   if last and last.get("glucose") is not None else []), per_row=4)

    if last:
        flags = [f for f in visit_flags(last) if f.severity != cr.INFO]
        for f in flags:
            ui.callout(f"Latest visit: {f.label} ({f.measurement})", f.message, tone=ui.SEVERITY_TONE[f.severity],
                       icon=ui.SEVERITY_ICON[f.severity], source="; ".join(f.source_ids))
        ui.disclaimer("Flags compare recorded measurements with published reference values. They are not diagnoses - discuss with a qualified clinician.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("Health trends")
        df = _visits_df(visits)
        fig = bp_chart(df)
        st.plotly_chart(fig, use_container_width=True, key=f"pp_dash_bp_{p['patient_id']}") if fig else _empty_msg("blood pressure")
    with right:
        ui.section("Upcoming appointments")
        up = upcoming_appointments(edd, appts, p.get("para"), today, 4)
        if not up:
            ui.callout("Nothing upcoming", "No scheduled or guideline-suggested visits remain.", tone="grey")
        for a in up:
            tag = "Scheduled" if a["kind"] == "scheduled" else "Suggested (NICE schedule)"
            ui.callout(f"{a['appt_date']:%a %d %b %Y} · {tag}", a["title"], tone="blue" if a["kind"] == "scheduled" else "grey", icon="📅")
        ui.section("Next milestones")
        ms = [m for m in milestones_with_status(edd, today) if m["status"] != "done"][:3]
        for m in ms:
            ui.callout(m["title"], f"Weeks {m['start_week']}-{m['end_week']} · from {m['start_date']:%d %b %Y}. {m['detail']}",
                       tone="pink" if m["status"] == "current" else "grey", icon="⭐" if m["status"] == "current" else "🔹", source=m["source"])

    _model_assessment(p, last, predictor)


def _tone(flags):
    if any(f.severity == cr.URGENT for f in flags):
        return "red"
    return "amber" if any(f.severity == cr.REVIEW for f in flags) else "green"


def _model_assessment(p, last, predictor):
    if predictor is None or last is None:
        return
    with st.expander("🤖 Assess the latest visit with Maternova's maternal risk model"):
        st.caption("Pre-filled from the latest visit. Glucose and temperature are required by the model; replace any default that was not recorded.")
        c = st.columns(3)
        age = c[0].number_input("Age", 10, 70, int(min(max(p["age"], 10), 70)), key="pm_age")
        sbp = c[1].number_input("Systolic BP", 50, 200, int(min(max(last["systolic"], 50), 200)), key="pm_sbp")
        dbp = c[2].number_input("Diastolic BP", 30, 130, int(min(max(last["diastolic"], 30), 130)), key="pm_dbp")
        gl = last.get("glucose")
        bs = c[0].number_input("Glucose (mmol/L)", 1.0, 25.0, float(min(max(gl, 1.0), 25.0)) if gl else 5.0, 0.1,
                               key="pm_bs", help="Not recorded at this visit - default shown." if not gl else None)
        temp_v = last.get("body_temp")
        temp = c[1].number_input("Temperature (°C)", 34.0, 42.0, float(min(max(temp_v, 34.0), 42.0)) if temp_v else 37.0, 0.1,
                                 key="pm_temp", help="Not recorded at this visit - default shown." if not temp_v else None)
        hr = c[2].number_input("Heart rate", 40, 160, int(min(max(last["heart_rate"], 40), 160)), key="pm_hr")
        gtype = last.get("glucose_type") if gl else None
        if st.button("Run maternal risk model", key="pm_run"):
            try:
                ctx = predictor(age, sbp, dbp, bs, temp, hr)
                ctx["inputs"]["glucose_type"] = gtype
                ctx["source"] = f"Pregnancy Progress · {p['display_name']} · visit {last['visit_date']}"
                st.session_state[rec.MATERNAL_KEY] = ctx
                st.success(f"Model result: {ctx['classification']} ({ctx['confidence']:.1f}% confidence). "
                           "Open **Clinical Recommendations** in the sidebar for the full explanation.")
            except Exception as e:
                st.error(f"Prediction error: {e}")


def _tab_timeline(db, owner, p, appts, today):
    edd = date.fromisoformat(p["edd"])
    ga = gc.gestational_age(edd, today)
    ui.tiles([("Current week", f"{ga.weeks + 1}", f"Completed: {ga.text}", "pink"),
              ("Trimester", gc.TRIMESTER_LABELS[ga.trimester], gc.TRIMESTER_RANGES[ga.trimester], "pink"),
              ("Days to delivery (EDD)", str(gc.days_until_edd(edd, today)), f"EDD {edd:%d %b %Y}", "pink")], per_row=3)
    st.plotly_chart(timeline_figure(edd, today, appts), use_container_width=True, key=f"pp_timeline_{p['patient_id']}")
    st.caption("Gestational age updates automatically from today's date. Milestone windows are typical guideline windows; your care team's plan takes precedence.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Milestones")
        for m in milestones_with_status(edd, today):
            icon, tone = {"done": ("✅", "green"), "current": ("⭐", "pink"), "upcoming": ("🔹", "grey")}[m["status"]]
            ui.callout(f"{m['title']} · weeks {m['start_week']}-{m['end_week']}", f"{m['start_date']:%d %b %Y} → {m['end_date']:%d %b %Y}. {m['detail']}",
                       tone=tone, icon=icon, source=m["source"])
    with c2:
        ui.section("Appointments")
        with st.form(f"appt_form_{p['patient_id']}", clear_on_submit=True):
            ad = st.date_input("Appointment date", value=today + timedelta(days=7), min_value=today, max_value=today + timedelta(days=330))
            title = st.text_input("Title", max_chars=120, placeholder="e.g. Anomaly scan")
            notes = st.text_input("Notes (optional)", max_chars=500)
            ok = st.form_submit_button("➕ Add appointment")
        if ok:
            clean, errs = v.validate_appointment({"appt_date": ad, "title": title, "notes": notes}, today)
            if errs:
                _errors(errs)
            else:
                try:
                    db.add_appointment(owner, p["patient_id"], clean)
                    _flash("Appointment added.")
                    st.rerun()
                except DatabaseError as e:
                    st.error(str(e))
        for a in appts:
            cols = st.columns([5, 1, 1])
            cols[0].markdown(f"{'✅ ~~' if a['completed'] else '📅 '}**{a['appt_date']}** · {a['title']}{'~~' if a['completed'] else ''}")
            if cols[1].button("✔", key=f"done_{a['id']}", help="Mark done"):
                db.set_appointment_completed(owner, p["patient_id"], a["id"], not a["completed"]); st.rerun()
            if cols[2].button("🗑", key=f"delap_{a['id']}", help="Delete"):
                db.delete_appointment(owner, p["patient_id"], a["id"]); st.rerun()


def _tab_visits(db, owner, p, visits, today):
    edd = date.fromisoformat(p["edd"])
    ui.section("Add an antenatal visit", "Gestational age is calculated automatically from the visit date and the pregnancy's EDD.")
    last = visits[-1] if visits else {}
    with st.form(f"visit_form_{p['patient_id']}", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        vdate = c1.date_input("Visit date", value=today, max_value=today, min_value=gc.lmp_from_edd(edd))
        sbp = c2.number_input("Systolic BP (mmHg)", 50, 260, int(last.get("systolic", 120)))
        dbp = c3.number_input("Diastolic BP (mmHg)", 30, 160, int(last.get("diastolic", 80)))
        c4, c5, c6 = st.columns(3)
        weight = c4.number_input("Weight (kg)", 25.0, 250.0, float(last.get("weight_kg", 65.0)), 0.1)
        hr = c5.number_input("Heart rate (bpm)", 30, 220, int(last.get("heart_rate", 80)))
        temp_on = c6.checkbox("Record temperature")
        temp = c6.number_input("Body temperature (°C)", 30.0, 45.0, 37.0, 0.1)
        c7, c8 = st.columns(2)
        gl_on = c7.checkbox("Record blood glucose")
        glucose = c7.number_input("Blood glucose (mmol/L)", 1.0, 40.0, 5.0, 0.1)
        gtype = c8.selectbox("Glucose sample type", v.GLUCOSE_TYPES)
        obs = st.text_area("Relevant observations", max_chars=v.MAX_TEXT)
        notes = st.text_area("Clinician notes", max_chars=v.MAX_TEXT)
        ok = st.form_submit_button("➕ Save visit")
    if ok:
        clean, errs = v.validate_visit({"visit_date": vdate, "systolic": sbp, "diastolic": dbp, "glucose": glucose if gl_on else None,
                                        "glucose_type": gtype, "weight_kg": weight, "heart_rate": hr,
                                        "body_temp": temp if temp_on else None, "observations": obs, "clinician_notes": notes}, edd, today)
        if errs:
            _errors(errs)
        else:
            try:
                db.add_visit(owner, p["patient_id"], clean)
                gaw = gc.GestationalAge(clean["ga_days"]).text
                _flash(f"Visit saved ({gaw}).")
                st.rerun()
            except DatabaseError as e:
                st.error(str(e))

    ui.section("Visit history", "Chronological, oldest first.")
    if not visits:
        ui.callout("No visits recorded", "Saved visits will appear here.", tone="grey", icon="🗒️")
        return
    rows = []
    for vr in visits:
        fl = [f for f in visit_flags(vr) if f.severity != cr.INFO]
        rows.append({"Date": vr["visit_date"], "GA": gc.GestationalAge(vr["ga_days"]).text, "BP": f"{vr['systolic']}/{vr['diastolic']}",
                     "Glucose": "" if vr["glucose"] is None else f"{vr['glucose']:.1f} ({vr['glucose_type']})", "Weight (kg)": vr["weight_kg"],
                     "HR": vr["heart_rate"], "Temp": "" if vr["body_temp"] is None else vr["body_temp"],
                     "Flags": "⚠ " + ", ".join(f.label for f in fl) if fl else "-"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    for vr in reversed(visits):
        if vr["observations"] or vr["clinician_notes"]:
            with st.expander(f"Notes · {vr['visit_date']} ({gc.GestationalAge(vr['ga_days']).text})"):
                if vr["observations"]:
                    st.markdown(f"**Observations:** {vr['observations']}")
                if vr["clinician_notes"]:
                    st.markdown(f"**Clinician notes:** {vr['clinician_notes']}")
    with st.expander("Delete a visit"):
        opts = {f"{vr['visit_date']} · {vr['systolic']}/{vr['diastolic']}": vr["id"] for vr in visits}
        pick = st.selectbox("Visit", list(opts), key="del_visit_pick")
        if st.checkbox("I understand this cannot be undone", key="del_visit_ok") and st.button("Delete visit"):
            db.delete_visit(owner, p["patient_id"], opts[pick]); _flash("Visit deleted."); st.rerun()


def _tab_trends(visits):
    df = _visits_df(visits)
    if df.empty:
        _empty_msg("health trend")
        return
    mode = st.radio("X-axis", ["Gestational week", "Date"], horizontal=True)
    if len(df) == 1:
        st.info("Only one visit recorded - trends need at least two points; the single reading is shown as a marker.")
    c1, c2 = st.columns(2, gap="medium")
    for col, fn, name in ((c1, bp_chart, "blood pressure"), (c2, weight_chart, "weight"), (c1, hr_chart, "heart rate"), (c2, glucose_chart, "glucose")):
        with col:
            fig = fn(df, mode)
            st.plotly_chart(fig, use_container_width=True, key=f"pp_trend_{name}") if fig else _empty_msg(name)
    ui.disclaimer("Highlighted points use only published reference values (ACOG, NICE, WHO, AHA - see Clinical Recommendations → Rule sources). "
                  "A highlighted point is not a diagnosis.")


def _tab_data(db, owner, p, visits):
    ui.section("Backup & restore", "Local storage on Streamlit Community Cloud is temporary - download a backup regularly.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.download_button("⬇️ Download workspace backup (JSON)", db.export_workspace(owner), "maternova_workspace_backup.json",
                           "application/json", use_container_width=True)
        if visits:
            st.download_button("⬇️ Download this patient's visits (CSV)", _visits_df(visits).drop(columns=["id"]).to_csv(index=False),
                               f"{p['patient_id']}_visits.csv", "text/csv", use_container_width=True)
    with c2:
        up = st.file_uploader("Restore from a backup file", type=["json"])
        if up is not None and st.button("Restore backup"):
            try:
                n = db.import_workspace(owner, up.getvalue().decode("utf-8"))
                _flash(f"Restored {n} patient(s) with new patient IDs."); st.rerun()
            except (DatabaseError, UnicodeDecodeError) as e:
                st.error(str(e))
    ui.section("Delete this patient")
    if st.checkbox(f"Permanently delete {p['patient_id']} and all its visits and appointments", key="del_pt_ok") and st.button("Delete patient"):
        db.delete_patient(owner, p["patient_id"]); st.session_state.pop(PATIENT_KEY, None); _flash("Patient deleted."); st.rerun()


# ── page ─────────────────────────────────────────────────────────────────────
def render_pregnancy_progress_page(maternal_predictor=None):
    ui.inject_css()
    try:
        db = get_db()
    except DatabaseError as e:
        st.error(str(e)); return
    owner = _gate()
    _show_flash()
    if not owner:
        return

    top = st.columns([4, 1])
    top[0].markdown('<div class="section-header">🤰 Pregnancy Progress</div>', unsafe_allow_html=True)
    if top[1].button("🔒 Lock workspace"):
        for k in (OWNER_KEY, PATIENT_KEY):
            st.session_state.pop(k, None)
        st.rerun()
    try:
        patients = db.list_patients(owner)
    except DatabaseError as e:
        st.error(str(e)); return

    if not patients:
        ui.callout("Welcome", "Create the first pregnancy profile to start tracking. Use a pseudonymous identifier rather than a real name.", tone="pink", icon="🌸")
        _patient_form(db, owner)
        return

    ids = [x["patient_id"] for x in patients]
    labels = {x["patient_id"]: f"{x['display_name']} · {x['patient_id']}" for x in patients}
    if st.session_state.get(PATIENT_KEY) not in ids:
        st.session_state[PATIENT_KEY] = ids[0]
    sel = st.selectbox("Patient", ids, format_func=labels.get, key=PATIENT_KEY)

    try:
        p = db.get_patient(owner, sel)
        visits = db.list_visits(owner, sel)
        appts = db.list_appointments(owner, sel)
    except DatabaseError as e:
        st.error(str(e)); return
    today = gc.get_today()

    tabs = st.tabs(["📊 Dashboard", "🗓️ Timeline", "🩺 Visits", "📈 Trends", "👤 Profile", "💾 Data", "➕ New patient"])
    with tabs[0]:
        _tab_dashboard(db, owner, p, visits, appts, today, maternal_predictor)
    with tabs[1]:
        _tab_timeline(db, owner, p, appts, today)
    with tabs[2]:
        _tab_visits(db, owner, p, visits, today)
    with tabs[3]:
        _tab_trends(visits)
    with tabs[4]:
        _patient_form(db, owner, p)
    with tabs[5]:
        _tab_data(db, owner, p, visits)
    with tabs[6]:
        _patient_form(db, owner)
