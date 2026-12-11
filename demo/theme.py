"""Visual system for the Streamlit demo.

Typography is scaled up ~20% with targeted selectors (body copy, lede, cards,
metrics, tables, buttons, small text) rather than a naive global zoom, and h1
stays clamped so the title never overflows a 390 px viewport.
"""

from __future__ import annotations

import html
from typing import Any, Sequence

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

/* h1 grows modestly and stays clamped; break-word keeps long titles inside
   a 390 px viewport. The .page-head prefix outranks Streamlit's own heading
   rule so the mobile size actually applies. */
.stApp .page-head h1 {{
  font-size: clamp(2.05rem, 3.6vw, 3.6rem);
  line-height: 1.08;
  margin: 0 0 0.7rem 0;
  overflow-wrap: break-word;
}}

h2 {{
  font-size: clamp(1.55rem, 2.3vw, 2.1rem);
  margin-top: 1.2rem;
}}

h3 {{
  font-size: 1.5rem;
}}

h4 {{
  font-size: 1.2rem;
}}

p, li, label, [data-testid="stMarkdownContainer"] {{
  color: var(--text);
}}

/* Body copy +20% (16px -> 19.2px). */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {{
  font-size: 1.2rem;
  line-height: 1.6;
}}

[data-testid="stMarkdownContainer"] h3 {{
  font-size: 1.5rem;
}}

a {{
  color: var(--accent);
}}

code, .mono, [data-testid="stMetricValue"] {{
  font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
}}

/* Centred page head: title first, the 3D signal directly below it. */
.page-head {{
  text-align: center;
  max-width: 920px;
  margin: 0 auto;
}}

.page-head .lede {{
  margin-left: auto;
  margin-right: auto;
}}

.eyebrow {{
  color: var(--accent);
  font-size: 0.86rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 0.55rem;
}}

.lede {{
  color: var(--muted);
  font-size: 1.22rem;
  line-height: 1.6;
  max-width: 70ch;
}}

.hero {{
  padding: 0.35rem 0 0.9rem 0;
}}

/* One signal, one size, every view: centred with a sensible max width. */
.st-key-signal_wrap {{
  max-width: 660px;
  margin: 0.6rem auto 0 auto;
  background:
    radial-gradient(400px 260px at 50% 12%, rgba(34, 211, 238, 0.09), transparent 65%),
    linear-gradient(160deg, #101823 0%, #0b1119 100%);
  border: 1px solid var(--border);
  border-radius: 18px;
  overflow: hidden;
}}

.st-key-signal_wrap iframe {{
  display: block;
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

/* Accessible fallback navigation: only rendered when the 3D component is
   unavailable, deliberately small so it never competes with the signal. */
.st-key-fallback_nav {{
  max-width: 660px;
  margin: 0.6rem auto 0 auto;
}}

.st-key-fallback_nav [data-testid="stHorizontalBlock"] {{
  justify-content: center;
  flex-wrap: wrap;
  gap: 0.4rem;
}}

.st-key-fallback_nav button {{
  font-size: 0.95rem;
  padding: 0.3rem 0.85rem;
  border-radius: 999px;
}}

/* Reference navigation lives below the signal, not in it. */
.st-key-secondary_nav {{
  max-width: 780px;
  margin: 0.55rem auto 0 auto;
  text-align: center;
}}

/* Reference navigation mirrors the HOME plaque on the pole:
   dark sign, thin border, cyan bar above letterspaced uppercase text. */
.stApp .st-key-secondary_nav button {{
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: #111925;
  border: 1px solid #2a3a4d;
  border-radius: 5px;
  color: var(--muted);
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  padding: 0.58rem 0.75rem 0.36rem;
  text-transform: uppercase;
}}

.stApp .st-key-secondary_nav button::before {{
  content: "";
  position: absolute;
  top: 0.34rem;
  left: 50%;
  transform: translateX(-50%);
  width: 1.4rem;
  height: 2px;
  background: var(--accent);
  opacity: 0.45;
}}

.stApp .st-key-secondary_nav button:hover {{
  background: #16202d;
  border-color: var(--border);
  color: var(--text);
}}

.stApp .st-key-secondary_nav button:hover::before {{
  opacity: 0.8;
}}

.stApp .st-key-secondary_nav button p,
.stApp .st-key-secondary_nav button span {{
  color: var(--muted) !important;
  -webkit-text-fill-color: var(--muted) !important;
}}

.stApp .st-key-secondary_nav button:hover p,
.stApp .st-key-secondary_nav button:hover span {{
  color: var(--text) !important;
  -webkit-text-fill-color: var(--text) !important;
}}

/* Current reference page: the same accent state as the HOME plaque. */
.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"] {{
  background: rgba(34, 211, 238, 0.06) !important;
  border-color: rgba(34, 211, 238, 0.55) !important;
  color: var(--accent);
}}

.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"]::before {{
  opacity: 1;
}}

.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"] p,
.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"] span {{
  color: var(--accent) !important;
  -webkit-text-fill-color: var(--accent) !important;
}}

.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"]:hover {{
  background: rgba(34, 211, 238, 0.12) !important;
  border-color: rgba(34, 211, 238, 0.55) !important;
}}

.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"]:hover p,
.stApp .st-key-secondary_nav [data-testid="stBaseButton-primary"]:hover span {{
  color: var(--accent) !important;
  -webkit-text-fill-color: var(--accent) !important;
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
  font-size: 1.74rem;
  font-weight: 600;
  letter-spacing: -0.04em;
  color: var(--text);
}}

.kpi-label {{
  color: var(--muted);
  font-size: 0.91rem;
  line-height: 1.35;
  margin-top: 0.22rem;
}}

.kpi-note {{
  color: var(--green);
  font-size: 0.84rem;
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
  font-size: 0.89rem;
  padding: 0.38rem 0.55rem;
  white-space: nowrap;
}}

.arch-arrow {{
  color: var(--muted);
  font-size: 1.02rem;
}}

.panel {{
  background: linear-gradient(155deg, rgba(23, 33, 46, 0.72), rgba(14, 21, 30, 0.72));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
}}

/* A flex-column panel would otherwise stretch the inline badge to full width. */
.panel > .badge {{
  align-self: flex-start;
}}

.badge {{
  display: inline-block;
  border: 1px solid var(--border);
  border-radius: 999px;
  color: var(--muted);
  font-size: 0.79rem;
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
  font-size: 1.03rem;
  line-height: 1.55;
  margin: 0.8rem 0;
  padding: 0.7rem 0.9rem;
}}

.negative {{
  border: 1px solid rgba(245, 166, 35, 0.35);
  background: rgba(245, 166, 35, 0.06);
  border-radius: 12px;
  color: var(--text);
  font-size: 1.08rem;
  line-height: 1.6;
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
  font-size: 0.94rem;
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
  font-size: 0.94rem;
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
  font-size: 1.05rem;
}}

[data-testid="stMetricValue"] {{
  color: var(--text);
  font-size: 1.62rem;
}}

[data-testid="stMetricDelta"] {{
  font-size: 1.05rem;
}}

.stButton > button, .stDownloadButton > button {{
  background: rgba(18, 25, 35, 0.9);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 8px;
  font-weight: 600;
  font-size: 1.05rem;
  padding: 0.5rem 1rem;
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

/* Inline Method links inside captions: tertiary buttons read as text links. */
.stApp [class*="st-key-method_link"] button {{
  background: transparent;
  border-color: transparent;
  border-radius: 0;
  color: var(--accent);
  font-size: 0.9rem;
  font-weight: 600;
  height: auto;
  min-height: 0;
  padding: 0;
}}

.stApp [class*="st-key-method_link"] button:hover {{
  background: transparent;
  border-color: transparent;
  color: var(--accent);
  text-decoration: underline;
}}

/* Streamlit 1.68 renders primary buttons with this test id, and its own theme
   rule has higher specificity; override it so the lab's green is used. */
[data-testid="stBaseButton-primary"] {{
  background: var(--green) !important;
  border-color: var(--green) !important;
}}

[data-testid="stBaseButton-primary"]:hover {{
  background: #59e49b !important;
  border-color: #59e49b !important;
}}

[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span,
[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] {{
  color: #07120d !important;
  -webkit-text-fill-color: #07120d !important;
}}

/* Match the app accent on tabs and segmented controls (Streamlit's default
   primary is red, which would read as the Results state everywhere). */
[data-baseweb="tab-highlight"] {{
  background-color: var(--green) !important;
}}

[data-baseweb="tab"][aria-selected="true"] {{
  color: var(--text) !important;
}}

[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][data-selected="true"] {{
  border-bottom-color: var(--green) !important;
}}

[data-testid="stTab"] .react-aria-SelectionIndicator {{
  background-color: var(--green) !important;
}}

/* React-Aria segmented control (metric selector). */
[data-testid="stButtonGroup"] button[data-selected="true"] {{
  border-color: rgba(43, 213, 118, 0.55) !important;
  background: rgba(43, 213, 118, 0.12) !important;
}}

[data-testid="stButtonGroup"] button[data-selected="true"] p {{
  color: var(--green) !important;
}}

.stButton > button:disabled {{
  opacity: 0.45;
}}

/* Live-run action buttons are deliberately larger than the default. */
.st-key-live_actions button {{
  font-size: 1.2rem;
  padding: 0.8rem 1.2rem;
  border-radius: 10px;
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

[data-testid="stExpander"] summary {{
  font-size: 1.05rem;
}}

[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {{
  font-size: 1.08rem;
}}

.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {{
  background: rgba(18, 25, 35, 0.8);
}}

.stSelectbox label, .stMultiSelect label {{
  font-size: 1.05rem;
}}

.stSelectbox [data-baseweb="select"] > div {{
  font-size: 1.05rem;
}}

.stSelectbox input,
.stSelectbox [role="combobox"] {{
  font-size: 1.05rem;
}}

[role="listbox"] [role="option"],
[data-baseweb="menu"] li {{
  font-size: 1.05rem;
}}

[data-testid="stCaptionContainer"] {{
  font-size: 0.94rem;
}}

[data-testid="stProgress"] > div > div {{
  font-size: 0.94rem;
}}

hr {{
  border-color: var(--border);
}}

/* HTML data tables: +20% type versus the 14px canvas grid, full control over
   the best-value highlight. */
.table-scroll {{
  max-height: 440px;
  overflow: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
}}

table.data-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 1.05rem;
  line-height: 1.45;
  /* Streamlit gives bare tables a 1rem bottom margin. On the one-row session
     table that reads as an empty row, so let the following block start
     directly after the table. */
  margin: 0;
}}

table.data-table caption {{
  caption-side: top;
  text-align: left;
  color: var(--muted);
  font-size: 0.94rem;
  padding: 0.5rem 0.75rem;
}}

table.data-table th {{
  position: sticky;
  top: 0;
  background: #141d29;
  color: var(--muted);
  font-size: 0.91rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  text-align: left;
  padding: 0.6rem 0.75rem;
  border-bottom: 1px solid var(--border);
  z-index: 1;
}}

table.data-table td {{
  padding: 0.55rem 0.75rem;
  border-bottom: 1px solid rgba(30, 42, 56, 0.6);
  color: var(--text);
}}

.cell-subtitle {{
  display: block;
  margin-top: 0.1rem;
  color: var(--muted);
  font-size: 0.86rem;
  font-weight: 400;
  line-height: 1.3;
}}

table.data-table tbody tr:last-child td {{
  border-bottom: 0 !important;
}}

table.data-table td.num, table.data-table th.num {{
  font-family: "JetBrains Mono", Consolas, monospace;
  text-align: right;
  font-variant-numeric: tabular-nums;
}}

table.data-table td.best {{
  background: rgba(43, 213, 118, 0.10);
  box-shadow: inset 0 0 0 1px rgba(43, 213, 118, 0.45);
  font-weight: 600;
}}

.best-mark {{
  color: var(--green);
  margin-left: 0.3rem;
}}

.status-selected {{
  color: var(--green);
  font-weight: 600;
}}

table.data-table td.status-selected {{
  color: var(--green) !important;
  font-weight: 600;
}}

table.data-table td.status-muted {{
  color: var(--muted) !important;
}}

.sr-only {{
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  overflow: hidden;
  clip: rect(0 0 0 0);
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}}

/* Overview: three equal-height cards with bottom-aligned CTAs. */
.st-key-overview_cards [data-testid="stHorizontalBlock"] {{
  align-items: stretch;
}}

.st-key-overview_cards [data-testid="stColumn"] {{
  display: flex;
}}

.st-key-overview_cards [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  width: 100%;
}}

.st-key-overview_cards [data-testid="stElementContainer"]:has(.panel) {{
  flex: 1 1 auto;
  display: flex;
}}

.st-key-overview_cards .panel {{
  flex: 1 1 auto;
  display: flex;
  flex-direction: column;
}}

.st-key-overview_cards .panel .small {{
  flex: 1 1 auto;
}}

.st-key-overview_cards [data-testid="stButton"] {{
  margin-top: 0.7rem;
}}

/* Live selectors: one row of four equal-width boxes. */
.st-key-live_selectors [data-testid="stHorizontalBlock"] {{
  align-items: flex-end;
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
    font-size: 2.05rem;
  }}

  .stApp .page-head h1 {{
    font-size: 1.85rem !important;
    line-height: 1.12;
  }}

  /* Stack the overview cards and wrap the live controls 2x2. */
  .st-key-overview_cards [data-testid="stHorizontalBlock"] {{
    flex-direction: column;
  }}

  .st-key-live_selectors [data-testid="stHorizontalBlock"],
  .st-key-live_actions [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap;
  }}

  .st-key-live_selectors [data-testid="stColumn"],
  .st-key-live_actions [data-testid="stColumn"] {{
    flex: 1 1 42%;
    min-width: 42%;
  }}

  .st-key-paired_card [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap;
  }}

  .st-key-paired_card [data-testid="stColumn"] {{
    flex: 1 1 42%;
    min-width: 42%;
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


BEST_MARK = (
    '<span class="best-mark" aria-hidden="true">★</span>'
    '<span class="sr-only">(best value)</span>'
)


def html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    numeric_from: int = 1,
    text_columns: Sequence[int] = (),
    marks: dict[tuple[int, int], str] | None = None,
    classes: dict[tuple[int, int], str] | None = None,
    row_classes: dict[int, str] | None = None,
    subtitles: dict[tuple[int, int], str] | None = None,
    scroll: bool = False,
) -> str:
    """Render a styled HTML table; all cell text is escaped.

    ``marks`` adds trusted inline HTML (e.g. the best-value star) to a cell;
    ``classes`` adds CSS classes such as ``best``. ``numeric_from`` is the first
    column index rendered right-aligned in the mono face; ``text_columns``
    overrides individual columns (e.g. a Role or Source column) back to text.
    ``subtitles`` adds a muted second line under a cell's main text.
    """
    marks = marks or {}
    classes = classes or {}
    row_classes = row_classes or {}
    subtitles = subtitles or {}
    text_columns = set(text_columns)
    parts = ['<table class="data-table">']
    parts.append("<thead><tr>")
    for index, header in enumerate(headers):
        cls = ' class="num"' if index >= numeric_from and index not in text_columns else ""
        parts.append(f"<th{cls}>{esc(header)}</th>")
    parts.append("</tr></thead><tbody>")
    for r, row in enumerate(rows):
        row_cls = f' class="{esc(row_classes[r])}"' if r in row_classes else ""
        parts.append(f"<tr{row_cls}>")
        for c, cell in enumerate(row):
            css = []
            if c >= numeric_from and c not in text_columns:
                css.append("num")
            if (r, c) in classes:
                css.append(classes[(r, c)])
            cls = f' class="{" ".join(css)}"' if css else ""
            mark = marks.get((r, c), "")
            subtitle = subtitles.get((r, c))
            body = esc(cell)
            if subtitle:
                body += f'<span class="cell-subtitle">{esc(subtitle)}</span>'
            parts.append(f"<td{cls}>{body}{mark}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    table = "".join(parts)
    if scroll:
        return f'<div class="table-scroll">{table}</div>'
    return table