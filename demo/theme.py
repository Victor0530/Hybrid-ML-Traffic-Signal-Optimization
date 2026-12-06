"""Visual system for the Streamlit demo."""

from __future__ import annotations

import html

import streamlit as st

from demo.config import COLORS

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&"
    "family=Space+Grotesk:wght@500;600;700&display=swap');"
)

CSS = f"""
{FONT_IMPORT}

:root {{
  --bg: {COLORS['background']};
  --surface: {COLORS['surface']};
  --border: {COLORS['border']};
  --text: {COLORS['text']};
  --muted: {COLORS['muted']};
  --green: {COLORS['green']};
  --amber: {COLORS['amber']};
  --red: {COLORS['red']};
  --accent: {COLORS['accent']};
}}

html, body, [class*="css"] {{
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}}

.stApp {{
  background:
    radial-gradient(900px 500px at 18% -10%, rgba(34, 211, 238, 0.07), transparent 60%),
    radial-gradient(700px 500px at 95% 10%, rgba(43, 213, 118, 0.05), transparent 55%),
    var(--bg);
  color: var(--text);
}}

[data-testid="stSidebar"], [data-testid="stSidebarNav"] {{
  display: none;
}}

header[data-testid="stHeader"] {{
  background: transparent;
}}

[data-testid="stAppDeployButton"] {{
  display: none;
}}

.block-container {{
  max-width: 1440px;
  padding-top: 1.25rem;
  padding-bottom: 3rem;
}}

h1, h2, h3, h4 {{
  font-family: "Space Grotesk", "Inter", "Segoe UI", sans-serif;
  letter-spacing: -0.025em;
  color: var(--text);
}}

h1 {{
  font-size: clamp(2rem, 3.1vw, 3.25rem);
  line-height: 1.05;
  margin: 0 0 0.7rem 0;
}}

h2 {{
  font-size: clamp(1.35rem, 2vw, 1.8rem);
  margin-top: 1.2rem;
}}

p, li, label, [data-testid="stMarkdownContainer"] {{
  color: var(--text);
}}

a {{
  color: var(--accent);
}}

code, .mono, [data-testid="stMetricValue"] {{
  font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
}}

.eyebrow {{
  color: var(--accent);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 0.55rem;
}}

.lede {{
  color: var(--muted);
  font-size: 1.02rem;
  line-height: 1.65;
  max-width: 70ch;
}}

.hero {{
  padding: 0.35rem 0 0.9rem 0;
}}

.signal-frame {{
  background:
    radial-gradient(400px 260px at 50% 12%, rgba(34, 211, 238, 0.09), transparent 65%),
    linear-gradient(160deg, #101823 0%, #0b1119 100%);
  border: 1px solid var(--border);
  border-radius: 18px;
  overflow: hidden;
  position: relative;
}}

.signal-frame::after {{
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(180deg, transparent 70%, rgba(10, 14, 20, 0.7));
}}

.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.7rem;
  margin: 1.1rem 0 1.25rem 0;
}}

.kpi {{
  background: linear-gradient(155deg, rgba(23, 33, 46, 0.9), rgba(14, 21, 30, 0.9));
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.9rem 1rem;
}}

.kpi-value {{
  font-family: "JetBrains Mono", Consolas, monospace;
  font-size: 1.45rem;
  font-weight: 600;
  letter-spacing: -0.04em;
  color: var(--text);
}}

.kpi-label {{
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.35;
  margin-top: 0.22rem;
}}

.kpi-note {{
  color: var(--green);
  font-size: 0.7rem;
  margin-top: 0.3rem;
}}

.arch {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  margin: 0.9rem 0 0.2rem 0;
}}

.arch-node {{
  border: 1px solid var(--border);
  background: rgba(18, 25, 35, 0.85);
  border-radius: 8px;
  color: var(--text);
  font-size: 0.74rem;
  padding: 0.38rem 0.55rem;
  white-space: nowrap;
}}

.arch-arrow {{
  color: var(--muted);
  font-size: 0.85rem;
}}

.panel {{
  background: linear-gradient(155deg, rgba(23, 33, 46, 0.72), rgba(14, 21, 30, 0.72));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
}}

.badge {{
  display: inline-block;
  border: 1px solid var(--border);
  border-radius: 999px;
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  padding: 0.24rem 0.55rem;
  text-transform: uppercase;
}}

.badge-live {{
  border-color: rgba(43, 213, 118, 0.45);
  color: var(--green);
}}

.badge-replay {{
  border-color: rgba(245, 166, 35, 0.45);
  color: var(--amber);
}}

.note {{
  border-left: 2px solid var(--accent);
  background: rgba(34, 211, 238, 0.055);
  border-radius: 0 8px 8px 0;
  color: var(--muted);
  font-size: 0.86rem;
  line-height: 1.55;
  margin: 0.8rem 0;
  padding: 0.7rem 0.9rem;
}}

.negative {{
  border: 1px solid rgba(245, 166, 35, 0.35);
  background: rgba(245, 166, 35, 0.06);
  border-radius: 12px;
  color: var(--text);
  padding: 1rem 1.1rem;
}}

.negative strong {{
  color: var(--amber);
}}

.muted {{
  color: var(--muted);
}}

.small {{
  color: var(--muted);
  font-size: 0.78rem;
  line-height: 1.55;
}}

.section-title {{
  margin: 1.4rem 0 0.55rem 0;
}}

.section-title h2 {{
  margin: 0;
}}

.divider {{
  border-top: 1px solid var(--border);
  margin: 1.5rem 0;
}}

.footer {{
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.78rem;
  margin-top: 2.2rem;
  padding-top: 1rem;
}}

/* Streamlit widgets */
[data-testid="stMetric"] {{
  background: rgba(18, 25, 35, 0.75);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.7rem 0.85rem;
}}

[data-testid="stMetricLabel"] {{
  color: var(--muted);
}}

[data-testid="stMetricValue"] {{
  color: var(--text);
  font-size: 1.35rem;
}}

.stButton > button, .stDownloadButton > button {{
  background: rgba(18, 25, 35, 0.9);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 8px;
  font-weight: 600;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: var(--accent);
  color: var(--accent);
}}

.stButton > button[kind="primary"] {{
  background: var(--green);
  border-color: var(--green);
  color: #07120d;
}}

.stButton > button[kind="primary"]:hover {{
  background: #59e49b;
  border-color: #59e49b;
  color: #07120d;
}}

[data-testid="stDataFrame"] {{
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}}

[data-testid="stExpander"] {{
  border: 1px solid var(--border);
  border-radius: 10px;
  background: rgba(18, 25, 35, 0.5);
}}

.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {{
  background: rgba(18, 25, 35, 0.8);
}}

hr {{
  border-color: var(--border);
}}

@media (max-width: 760px) {{
  .block-container {{
    padding-left: 0.8rem;
    padding-right: 0.8rem;
  }}

  .kpi-grid {{
    grid-template-columns: 1fr;
  }}

  h1 {{
    font-size: 2rem;
  }}
}}
"""


def inject_theme() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def kpi(value: str, label: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{esc(note)}</div>' if note else ""
    return (
        '<div class="kpi">'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-label">{esc(label)}</div>'
        f"{note_html}"
        "</div>"
    )


def badge(text: str, kind: str = "") -> str:
    extra = f" badge-{kind}" if kind else ""
    return f'<span class="badge{extra}">{esc(text)}</span>'
