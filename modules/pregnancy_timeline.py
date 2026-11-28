"""Pregnancy timeline: trimester bands, milestones, suggested antenatal schedule, upcoming appointments.

Milestone windows and the routine-visit schedule are *typical guideline windows* (sources cited per item).
Local protocols and the patient's own care team take precedence.
"""
from __future__ import annotations

from datetime import date

import plotly.graph_objects as go

from utils.gestational_calculator import PREGNANCY_DAYS, date_at_ga, gestational_age_days

# (start_week, end_week, title, detail, source id)
MILESTONES = [
    (0, 0, "Start of dated pregnancy", "Day 1 of the dating period (LMP, or the equivalent implied by the ultrasound EDD).", "ACOG-CO700"),
    (8, 10, "Antenatal booking", "Booking appointment, ideally by about 10 weeks.", "NICE-NG201"),
    (10, 13, "Dating scan window", "Ultrasound dating is offered between 10+0 and 13+6 weeks.", "NICE-NG201"),
    (13, 13, "Second trimester begins", "Trimester 2 starts at 13+0 weeks.", "ACOG-CO700"),
    (18, 20, "Anomaly scan window", "Mid-pregnancy anomaly scan is offered between 18+0 and 20+6 weeks.", "NICE-NG201"),
    (24, 28, "Gestational-diabetes screening window", "Screening for gestational diabetes is typically done at 24-28 weeks.", "ACOG-PB190"),
    (28, 28, "Third trimester begins", "Trimester 3 starts at 28+0 weeks.", "ACOG-CO700"),
    (36, 37, "Group B strep screening window", "Screening is recommended at 36+0 to 37+6 weeks where this is part of local practice.", "ACOG-CO797"),
    (37, 37, "Early term", "37+0 to 38+6 weeks is 'early term'; before 37+0 is preterm.", "ACOG-CO579"),
    (39, 39, "Full term", "39+0 to 40+6 weeks is 'full term'.", "ACOG-CO579"),
    (40, 40, "Estimated due date", "Day 280 of the pregnancy. Most babies are born before or after this date.", "ACOG-CO579"),
    (41, 41, "Late term", "41+0 to 41+6 weeks is 'late term'.", "ACOG-CO579"),
]

NULLIPAROUS_WEEKS = [10, 16, 25, 28, 31, 34, 36, 38, 40, 41]
PAROUS_WEEKS = [10, 16, 28, 34, 36, 38, 41]


def milestone_status(ga_days: int, start_w: int, end_w: int) -> str:
    start, end = start_w * 7, end_w * 7 + 6
    if ga_days > end:
        return "done"
    if ga_days >= start:
        return "current"
    return "upcoming"


def build_milestones(edd: date):
    return [{"start_week": s, "end_week": e, "title": t, "detail": d, "source": src,
             "start_date": date_at_ga(edd, s), "end_date": date_at_ga(edd, e, 6)} for s, e, t, d, src in MILESTONES]


def milestones_with_status(edd: date, today: date):
    ga = gestational_age_days(edd, today)
    out = build_milestones(edd)
    for m in out:
        m["status"] = milestone_status(ga, m["start_week"], m["end_week"])
    return out


def suggested_schedule(edd: date, para: int | None):
    """NICE NG201 routine-visit schedule (nulliparous 10 visits, parous 7).  Unknown parity -> nulliparous."""
    weeks = PAROUS_WEEKS if (para is not None and para > 0) else NULLIPAROUS_WEEKS
    return [{"appt_date": date_at_ga(edd, w), "title": f"Routine antenatal visit (about {w} weeks)",
             "kind": "guideline", "week": w} for w in weeks]


def upcoming_appointments(edd: date, appointments: list[dict], para, today: date, limit: int = 6):
    """User-scheduled (not completed) + guideline-suggested visits that are still ahead, soonest first."""
    items = [{"appt_date": date.fromisoformat(a["appt_date"]), "title": a["title"], "kind": "scheduled",
              "notes": a.get("notes", ""), "id": a["id"]}
             for a in appointments if not a["completed"] and date.fromisoformat(a["appt_date"]) >= today]
    booked_dates = [i["appt_date"] for i in items]
    for s in suggested_schedule(edd, para):
        if s["appt_date"] >= today and all(abs((s["appt_date"] - b).days) > 7 for b in booked_dates):
            items.append(s)
    items.sort(key=lambda x: x["appt_date"])
    return items[:limit]


def timeline_figure(edd: date, today: date, appointments: list[dict] | None = None):
    ga_days = gestational_age_days(edd, today)
    ga_w = max(0.0, min(42.0, ga_days / 7))
    fig = go.Figure()
    bands = [(0, 13, "#FCE7F3", "Trimester 1", "Weeks 1-12"), (13, 28, "#FBCFE8", "Trimester 2", "Weeks 13-27"),
             (28, 40, "#F9A8D4", "Trimester 3", "Week 28 → delivery")]
    for x0, x1, color, name, rng in bands:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, fillcolor=color, line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=0.5, text=f"<b>{name}</b><br><span style='font-size:11px'>{rng}</span>",
                           showarrow=False, font=dict(color="#831843", size=13))
    # progress overlay
    fig.add_shape(type="rect", x0=0, x1=min(ga_w, 40), y0=0, y1=0.14, fillcolor="#BE185D", line_width=0)
    # milestones
    ms = build_milestones(edd)
    fig.add_trace(go.Scatter(
        x=[m["start_week"] for m in ms], y=[0.86] * len(ms), mode="markers",
        marker=dict(symbol="diamond", size=11, color="#9D174D", line=dict(color="white", width=1)),
        text=[f"<b>{m['title']}</b><br>Weeks {m['start_week']}-{m['end_week']}<br>{m['start_date']:%d %b %Y}" for m in ms],
        hovertemplate="%{text}<extra></extra>", name="Milestones"))
    # appointments
    appts = [a for a in (appointments or []) if not a["completed"]]
    if appts:
        xs = [gestational_age_days(edd, date.fromisoformat(a["appt_date"])) / 7 for a in appts]
        fig.add_trace(go.Scatter(x=xs, y=[0.2] * len(xs), mode="markers",
                                 marker=dict(symbol="circle", size=10, color="#2563EB", line=dict(color="white", width=1)),
                                 text=[f"<b>{a['title']}</b><br>{a['appt_date']}" for a in appts],
                                 hovertemplate="%{text}<extra></extra>", name="Appointments"))
    if 0 <= ga_days <= 42 * 7:
        fig.add_vline(x=ga_w, line_color="#111827", line_width=2.5, line_dash="solid")
        fig.add_annotation(x=ga_w, y=1.12, text=f"<b>Today · {ga_days // 7}w {ga_days % 7}d</b>", showarrow=False,
                           font=dict(color="#fff", size=12), bgcolor="#111827", borderpad=4)
    fig.update_layout(
        height=250, margin=dict(l=10, r=10, t=30, b=40), plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(range=[-1, 42], dtick=4, title="Gestational age (weeks)", showgrid=False),
        yaxis=dict(range=[0, 1.2], visible=False), legend=dict(orientation="h", y=-0.35, x=0),
        font=dict(family="DM Sans, sans-serif"))
    return fig
