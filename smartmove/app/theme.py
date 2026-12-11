"""Dark / light presentation. Colors are CSS variables so both modes share one layout."""

from __future__ import annotations

import html

import streamlit as st

from constants import ACTIVITY_COLORS, pretty_activity


def inject_theme(theme: str) -> None:
    if theme == "light":
        variables = """
        --bg: #F3F6FB;
        --bg-glow-a: rgba(45, 212, 191, 0.08);
        --bg-glow-b: rgba(59, 130, 246, 0.06);
        --card: #FFFFFF;
        --elev: #E7EEF7;
        --text: #10233A;
        --muted: #5C6E84;
        --border: rgba(16, 35, 58, 0.12);
        --shadow: 0 10px 30px rgba(16, 35, 58, 0.06);
        --input: #FFFFFF;
        --header: rgba(243, 246, 251, 0.92);
        --ok: #0F766E;
        --warn: #B45309;
        --bad: #B91C1C;
        """
    else:
        variables = """
        --bg: #07111F;
        --bg-glow-a: rgba(45, 212, 191, 0.09);
        --bg-glow-b: rgba(59, 130, 246, 0.10);
        --card: #0D1B2A;
        --elev: #12263A;
        --text: #E6F1FF;
        --muted: #8FA3B8;
        --border: rgba(143, 163, 184, 0.16);
        --shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
        --input: #0D1B2A;
        --header: rgba(7, 17, 31, 0.88);
        --ok: #99F6E4;
        --warn: #FBBF24;
        --bad: #FCA5A5;
        """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

        :root {{ {variables} }}

        html, body, [class*="css"] {{
            font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(900px 420px at 0% -10%, var(--bg-glow-a), transparent 55%),
                radial-gradient(700px 380px at 100% 0%, var(--bg-glow-b), transparent 50%),
                var(--bg);
            color: var(--text);
        }}

        .stApp p, .stApp li, .stApp label,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] {{
            color: var(--text);
        }}

        header[data-testid="stHeader"] {{
            background: var(--header);
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.4rem;
            max-width: 1240px;
        }}

        section[data-testid="stSidebar"] {{
            background: #07111F !important;
            border-right: 1px solid rgba(143, 163, 184, 0.14);
        }}

        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] small {{
            color: #E6F1FF;
        }}

        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] .brand-sub,
        section[data-testid="stSidebar"] .side-note {{
            color: #8FA3B8 !important;
        }}

        section[data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background: transparent;
            color: #C5D4E6;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.45rem 0.7rem;
            font-weight: 560;
            box-shadow: none;
        }}

        section[data-testid="stSidebar"] .stButton > button:hover {{
            background: #12263A;
            color: #E6F1FF;
            border-color: transparent;
        }}

        section[data-testid="stSidebar"] [class*="st-key-nav_"] {{
            margin-bottom: -0.35rem;
        }}

        .stApp .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid var(--border);
            background: var(--elev);
            color: var(--text);
        }}

        .stApp .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {{
            background: linear-gradient(90deg, #14B8A6, #2DD4BF);
            color: #042028;
            border: none;
        }}

        .stApp .stButton > button:focus {{
            box-shadow: 0 0 0 2px rgba(45, 212, 191, 0.35);
        }}

        [data-baseweb="select"] > div,
        .stTextInput input, .stNumberInput input, .stTextArea textarea {{
            background: var(--input) !important;
            color: var(--text) !important;
            -webkit-text-fill-color: var(--text) !important;
            border-color: var(--border) !important;
            border-radius: 10px !important;
        }}

        [data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--card);
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            box-shadow: var(--shadow);
        }}

        .brand-lockup {{
            display: flex;
            gap: 12px;
            align-items: center;
            margin: 0.2rem 0 0.8rem;
        }}

        .brand-mark {{
            width: 38px;
            height: 38px;
            border-radius: 12px;
            display: grid;
            place-items: center;
            font-family: "JetBrains Mono", ui-monospace, monospace;
            font-weight: 700;
            font-size: 13px;
            color: #042028;
            background: linear-gradient(145deg, #2DD4BF, #3B82F6);
            box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.35), 0 8px 20px rgba(45, 212, 191, 0.18);
        }}

        .brand-name {{
            font-weight: 700;
            letter-spacing: 0.14em;
            font-size: 14px;
            color: #F4FBFF;
        }}

        .brand-sub {{
            color: #8FA3B8;
            font-size: 11px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-top: 2px;
        }}

        .page-kicker {{
            color: #2DD4BF;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 4px;
        }}

        .page-title {{
            font-size: 30px;
            line-height: 1.15;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--text);
            margin: 0;
        }}

        .page-sub {{
            color: var(--muted);
            font-size: 14.5px;
            line-height: 1.5;
            margin: 6px 0 14px;
            max-width: 760px;
        }}

        .section-title {{
            font-size: 16px;
            font-weight: 680;
            color: var(--text);
            margin: 8px 0 4px;
        }}

        .section-hint {{
            color: var(--muted);
            font-size: 13px;
            margin: 0 0 10px;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 12px;
            margin: 4px 0 16px;
        }}

        .kpi {{
            background: linear-gradient(180deg, rgba(45, 212, 191, 0.05), transparent 42%), var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 14px 16px 13px;
            box-shadow: var(--shadow);
            min-height: 104px;
        }}

        .kpi.accent {{
            border-color: rgba(45, 212, 191, 0.45);
            box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.08), var(--shadow);
        }}

        .kpi-label {{
            color: var(--muted);
            font-size: 11px;
            font-weight: 650;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}

        .kpi-value {{
            font-family: "JetBrains Mono", ui-monospace, monospace;
            font-size: 26px;
            font-weight: 650;
            letter-spacing: -0.04em;
            color: var(--text);
            margin-top: 8px;
            line-height: 1.1;
        }}

        .kpi-note {{
            color: var(--muted);
            font-size: 12px;
            margin-top: 6px;
        }}

        .callout, .tour-banner, .predict-card, .step-card, .model-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            box-shadow: var(--shadow);
        }}

        .callout {{
            padding: 16px 18px;
            color: var(--text);
            line-height: 1.55;
            font-size: 14.5px;
            margin-bottom: 14px;
        }}

        .callout strong {{ color: var(--text); }}

        .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 14px; }}

        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            border-radius: 999px;
            padding: 5px 10px;
            font-size: 12px;
            font-weight: 620;
            border: 1px solid var(--border);
            color: var(--text);
            background: var(--elev);
        }}

        .pill.ok {{
            color: var(--ok);
            background: rgba(45, 212, 191, 0.12);
            border-color: rgba(45, 212, 191, 0.35);
        }}

        .pill.warn {{
            color: var(--warn);
            background: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.35);
        }}

        .pill.bad {{
            color: var(--bad);
            background: rgba(248, 113, 113, 0.12);
            border-color: rgba(248, 113, 113, 0.4);
        }}

        .tour-banner {{
            padding: 14px 16px 12px;
            margin-bottom: 14px;
            border-color: rgba(45, 212, 191, 0.35);
            background:
                linear-gradient(90deg, rgba(45, 212, 191, 0.08), transparent 55%),
                var(--card);
        }}

        .tour-kicker {{
            color: #2DD4BF;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }}

        .tour-copy {{
            color: var(--text);
            font-size: 14.5px;
            line-height: 1.55;
            margin: 6px 0 0;
        }}

        .pipeline {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 16px;
        }}

        .step-card {{
            padding: 14px 14px 12px;
            min-height: 118px;
        }}

        .step-index {{
            font-family: "JetBrains Mono", ui-monospace, monospace;
            color: #2DD4BF;
            font-size: 12px;
            font-weight: 700;
        }}

        .step-card b {{
            display: block;
            margin: 6px 0 4px;
            color: var(--text);
            font-size: 14px;
        }}

        .step-card p {{
            color: var(--muted);
            font-size: 12.5px;
            line-height: 1.45;
            margin: 0;
        }}

        .predict-card {{
            padding: 18px 18px 16px;
            border-color: rgba(45, 212, 191, 0.35);
            background:
                linear-gradient(160deg, rgba(45, 212, 191, 0.14), transparent 46%),
                var(--card);
            margin-bottom: 12px;
        }}

        .predict-kicker {{
            color: var(--muted);
            font-size: 11px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 700;
        }}

        .predict-activity {{
            font-size: 28px;
            font-weight: 720;
            letter-spacing: -0.03em;
            margin: 6px 0 4px;
        }}

        .predict-desc {{ color: var(--muted); font-size: 13.5px; margin: 0 0 10px; }}

        .meta-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px 12px;
        }}

        .meta-grid span {{
            display: block;
            color: var(--muted);
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}

        .meta-grid b {{
            color: var(--text);
            font-weight: 620;
            font-size: 13.5px;
        }}

        .check-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13.5px;
        }}

        .check-table td {{
            padding: 7px 0;
            border-bottom: 1px solid var(--border);
            vertical-align: top;
        }}

        .check-table td:first-child {{ color: var(--muted); width: 48%; }}
        .check-table td:last-child {{
            color: var(--text);
            font-family: "JetBrains Mono", ui-monospace, monospace;
            font-size: 12.5px;
            text-align: right;
        }}

        .model-card {{
            padding: 16px 18px;
        }}

        .model-card h3 {{
            margin: 0 0 8px;
            font-size: 16px;
            color: var(--text);
        }}

        .model-card p, .model-card li {{
            color: var(--muted);
            font-size: 13.5px;
            line-height: 1.5;
        }}

        .side-note {{
            color: #8FA3B8;
            font-size: 12px;
            line-height: 1.45;
            margin-top: 8px;
        }}

        .empty-state {{
            border: 1px dashed var(--border);
            border-radius: 16px;
            padding: 22px 16px;
            color: var(--muted);
            text-align: center;
            background: rgba(18, 38, 58, 0.25);
        }}

        @media (max-width: 900px) {{
            .pipeline {{ grid-template-columns: 1fr; }}
            .page-title {{ font-size: 24px; }}
            .meta-grid {{ grid-template-columns: 1fr; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def active_nav(page: str) -> None:
    st.markdown(
        f"""
        <style>
        section[data-testid="stSidebar"] .st-key-nav_{page} button {{
            background: linear-gradient(90deg, rgba(45,212,191,0.18), rgba(59,130,246,0.06)) !important;
            color: #2DD4BF !important;
            border: 1px solid rgba(45, 212, 191, 0.38) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-kicker">{html.escape(kicker)}</div>
        <h1 class="page-title">{html.escape(title)}</h1>
        <div class="page-sub">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, hint: str = "") -> None:
    hint_html = f'<div class="section-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="section-title">{html.escape(title)}</div>{hint_html}',
        unsafe_allow_html=True,
    )


def kpi_grid(cards: list[tuple[str, str, str]], accent_first: bool = False) -> None:
    parts = []
    for index, (label, value, note) in enumerate(cards):
        klass = "kpi accent" if accent_first and index == 0 else "kpi"
        parts.append(
            "<div class='{klass}'>"
            "<div class='kpi-label'>{label}</div>"
            "<div class='kpi-value'>{value}</div>"
            "<div class='kpi-note'>{note}</div>"
            "</div>".format(
                klass=klass,
                label=html.escape(label),
                value=html.escape(value),
                note=html.escape(note),
            )
        )
    st.markdown(f"<div class='kpi-grid'>{''.join(parts)}</div>", unsafe_allow_html=True)


def callout(text: str) -> None:
    st.markdown(f"<div class='callout'>{text}</div>", unsafe_allow_html=True)


def pills(items: list[tuple[str, str]]) -> None:
    chunks = []
    for kind, label in items:
        chunks.append(f"<span class='pill {html.escape(kind)}'>{html.escape(label)}</span>")
    st.markdown(f"<div class='pill-row'>{''.join(chunks)}</div>", unsafe_allow_html=True)


def prediction_card(activity: str, meta: list[tuple[str, str]]) -> None:
    color = ACTIVITY_COLORS.get(activity, "#2DD4BF")
    from constants import ACTIVITY_DESCRIPTIONS

    description = ACTIVITY_DESCRIPTIONS.get(activity, "")
    cells = "".join(
        f"<div><span>{html.escape(key)}</span><b>{html.escape(value)}</b></div>"
        for key, value in meta
    )
    st.markdown(
        f"""
        <div class="predict-card" style="border-top: 3px solid {color};">
            <div class="predict-kicker">Predicted activity</div>
            <div class="predict-activity" style="color:{color};">{html.escape(pretty_activity(activity))}</div>
            <p class="predict-desc">{html.escape(description)}</p>
            <div class="meta-grid">{cells}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def check_table(rows: list[tuple[str, str, str]]) -> None:
    body = []
    for label, value, state in rows:
        color = {"pass": "#14B8A6", "fail": "#F87171", "note": "#F59E0B"}.get(state, "inherit")
        body.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td style='color:{color}'>{html.escape(value)}</td>"
            "</tr>"
        )
    st.markdown(
        f"<table class='check-table'>{''.join(body)}</table>",
        unsafe_allow_html=True,
    )


def pipeline(steps: list[tuple[str, str, str]]) -> None:
    cards = []
    for index, title, body in steps:
        cards.append(
            "<div class='step-card'>"
            f"<div class='step-index'>{html.escape(index)}</div>"
            f"<b>{html.escape(title)}</b>"
            f"<p>{html.escape(body)}</p>"
            "</div>"
        )
    st.markdown(f"<div class='pipeline'>{''.join(cards)}</div>", unsafe_allow_html=True)


def empty_state(text: str) -> None:
    st.markdown(f"<div class='empty-state'>{html.escape(text)}</div>", unsafe_allow_html=True)
