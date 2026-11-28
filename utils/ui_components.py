"""Small HTML/CSS building blocks that extend Maternova's existing pink medical theme.

Uses <div>s (not <span>s) because the app's global CSS forces span colours.
All user-supplied text is HTML-escaped.
"""
from __future__ import annotations

from html import escape

import streamlit as st

TONES = {  # tone -> (background, border, strong text)
    "pink":  ("#FFF0F5", "#F9A8D4", "#9D174D"),
    "green": ("#ECFDF5", "#10B981", "#065F46"),
    "amber": ("#FFF7ED", "#F59E0B", "#92400E"),
    "red":   ("#FFF1F2", "#F43F5E", "#9F1239"),
    "blue":  ("#EFF6FF", "#60A5FA", "#1E40AF"),
    "grey":  ("#F9FAFB", "#D1D5DB", "#374151"),
}
SEVERITY_TONE = {"urgent": "red", "review": "amber", "info": "blue"}
SEVERITY_ICON = {"urgent": "🚨", "review": "⚠️", "info": "ℹ️"}
SEVERITY_LABEL = {"urgent": "Urgent", "review": "Needs review", "info": "For context"}

_CSS = """
<style>
.mv-hero{background:linear-gradient(135deg,#BE185D 0%,#EC4899 55%,#F9A8D4 100%);border-radius:18px;
  padding:26px 30px;margin-bottom:18px;box-shadow:0 8px 24px rgba(236,72,153,.25);}
.mv-hero-title{font-family:'DM Serif Display',serif;font-size:30px;color:#fff !important;line-height:1.15;}
.mv-hero-sub{font-size:14px;color:#FFE4EF !important;margin-top:6px;}
.mv-hero-pill{display:inline-block;background:rgba(255,255,255,.22);color:#fff !important;border-radius:999px;
  padding:4px 14px;font-size:12px;font-weight:600;margin:10px 8px 0 0;}
.mv-tile{background:#fff;border:1px solid #FBCFE8;border-radius:14px;padding:16px 18px;height:100%;
  box-shadow:0 2px 10px rgba(236,72,153,.07);}
.mv-tile-label{font-size:11px;font-weight:700;letter-spacing:.7px;text-transform:uppercase;color:#BE185D !important;}
.mv-tile-value{font-size:26px;font-weight:700;color:#111827 !important;margin-top:4px;line-height:1.2;}
.mv-tile-sub{font-size:12px;color:#6B7280 !important;margin-top:3px;}
.mv-badge{display:inline-block;border-radius:999px;padding:3px 12px;font-size:12px;font-weight:700;border:1.5px solid;}
.mv-callout{border-radius:12px;padding:14px 18px;margin:8px 0;border-left:5px solid;}
.mv-callout-title{font-weight:700;font-size:14px;}
.mv-callout-body{font-size:13px;margin-top:3px;line-height:1.55;color:#374151 !important;}
.mv-callout-src{font-size:11px;color:#6B7280 !important;margin-top:6px;}
.mv-urgent{background:linear-gradient(135deg,#9F1239,#E11D48);border-radius:14px;padding:18px 22px;margin:10px 0 16px 0;
  box-shadow:0 6px 20px rgba(225,29,72,.3);}
.mv-urgent-title{color:#fff !important;font-weight:700;font-size:17px;}
.mv-urgent-body{color:#FFE4E6 !important;font-size:14px;margin-top:6px;line-height:1.55;}
.mv-step{display:flex;gap:12px;align-items:flex-start;background:#fff;border:1px solid #FBCFE8;border-radius:12px;
  padding:11px 14px;margin:6px 0;}
.mv-step-n{min-width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#EC4899,#F472B6);color:#fff !important;
  font-weight:700;font-size:13px;display:flex;align-items:center;justify-content:center;}
.mv-step-t{font-size:14px;color:#1F2937 !important;line-height:1.5;}
.mv-bar{background:#FCE7F3;border-radius:999px;height:12px;overflow:hidden;}
.mv-bar-fill{background:linear-gradient(90deg,#EC4899,#BE185D);height:12px;border-radius:999px;}
.mv-row{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid #FCE7F3;font-size:13.5px;}
.mv-row-l{color:#6B7280 !important;} .mv-row-r{color:#111827 !important;font-weight:600;text-align:right;}
.stTabs [data-baseweb="tab"]{font-weight:600;}
.stTabs [aria-selected="true"]{color:#BE185D !important;}
.stTabs [data-baseweb="tab-highlight"]{background-color:#EC4899 !important;}
@media (max-width:700px){.mv-hero-title{font-size:23px}.mv-tile-value{font-size:21px}.mv-hero{padding:18px}}
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str = "", pills=()):
    pill_html = "".join(f'<div class="mv-hero-pill">{escape(str(p))}</div>' for p in pills)
    st.markdown(f'<div class="mv-hero"><div class="mv-hero-title">{escape(title)}</div>'
                f'<div class="mv-hero-sub">{escape(subtitle)}</div>{pill_html}</div>', unsafe_allow_html=True)


def tile(label: str, value: str, sub: str = "", tone: str = "pink") -> str:
    _, border, strong = TONES[tone]
    edge = f"border-left:5px solid {border};" if tone != "pink" else ""
    return (f'<div class="mv-tile" style="{edge}"><div class="mv-tile-label">{escape(label)}</div>'
            f'<div class="mv-tile-value" style="color:{strong} !important;">{escape(str(value))}</div>'
            f'<div class="mv-tile-sub">{escape(sub)}</div></div>')


def tiles(items, per_row: int = 4):
    """items: list of (label, value, sub, tone)."""
    for i in range(0, len(items), per_row):
        cols = st.columns(per_row, gap="small")
        for col, it in zip(cols, items[i:i + per_row]):
            col.markdown(tile(*it), unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)


def badge(text: str, tone: str = "pink") -> str:
    bg, border, strong = TONES[tone]
    return f'<div class="mv-badge" style="background:{bg};border-color:{border};color:{strong} !important;">{escape(text)}</div>'


def callout(title: str, body: str, tone: str = "pink", icon: str = "", source: str = ""):
    bg, border, strong = TONES[tone]
    src = f'<div class="mv-callout-src">Source: {escape(source)}</div>' if source else ""
    st.markdown(f'<div class="mv-callout" style="background:{bg};border-left-color:{border};">'
                f'<div class="mv-callout-title" style="color:{strong} !important;">{icon} {escape(title)}</div>'
                f'<div class="mv-callout-body">{escape(body)}</div>{src}</div>', unsafe_allow_html=True)


def urgent_banner(title: str, body: str):
    st.markdown(f'<div class="mv-urgent" role="alert"><div class="mv-urgent-title">🚨 {escape(title)}</div>'
                f'<div class="mv-urgent-body">{escape(body)}</div></div>', unsafe_allow_html=True)


def steps(items):
    html = "".join(f'<div class="mv-step"><div class="mv-step-n">{i}</div><div class="mv-step-t">{escape(t)}</div></div>'
                   for i, t in enumerate(items, 1))
    st.markdown(html, unsafe_allow_html=True)


def progress_bar(fraction: float, label: str = ""):
    pct = max(0, min(100, fraction * 100))
    st.markdown(f'<div class="mv-bar" role="progressbar" aria-valuenow="{pct:.0f}" aria-valuemin="0" aria-valuemax="100" '
                f'aria-label="{escape(label)}"><div class="mv-bar-fill" style="width:{pct:.1f}%"></div></div>', unsafe_allow_html=True)


def key_value_rows(rows):
    html = "".join(f'<div class="mv-row"><div class="mv-row-l">{escape(str(k))}</div><div class="mv-row-r">{escape(str(v))}</div></div>'
                   for k, v in rows)
    st.markdown(f'<div class="info-card" style="padding:8px 20px;">{html}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(f'<div class="section-header" style="font-size:22px;">{escape(title)}</div>'
                + (f'<div class="section-sub" style="margin-bottom:12px;">{escape(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


DISCLAIMER = ("Research prototype - not a diagnostic system. Model predictions are not confirmed diagnoses and these "
              "recommendations require interpretation by a qualified clinician. Maternova does not prescribe medication or treatment.")


def disclaimer(text: str = DISCLAIMER):
    st.markdown(f'<div class="disclaimer">⚠️ {escape(text)}</div>', unsafe_allow_html=True)
