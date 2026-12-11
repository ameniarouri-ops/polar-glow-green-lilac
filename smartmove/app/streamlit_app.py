"""SmartMove control center.

Run from the project root:

    python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for entry in (str(ROOT), str(APP_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import streamlit as st

from constants import NAV_ITEMS, TOUR_PAGES
from loaders import MODEL_PATH
from pages import (
    _context,
    render_about,
    render_benchmark,
    render_classifier,
    render_data,
    render_errors,
    render_features,
    render_final,
    render_methodology,
    render_overview,
    render_tour_banner,
)
from theme import active_nav, inject_theme

PAGES = {
    "overview": render_overview,
    "data": render_data,
    "methodology": render_methodology,
    "benchmark": render_benchmark,
    "final": render_final,
    "features": render_features,
    "errors": render_errors,
    "classifier": render_classifier,
    "about": render_about,
}


def _bootstrap_state() -> None:
    st.session_state.setdefault("page", "overview")
    st.session_state.setdefault("tour_on", False)
    st.session_state.setdefault("tour_step", 0)
    st.session_state.setdefault("theme_toggle", False)


def _sidebar(model_ready: bool) -> None:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">SM</div>
            <div>
                <div class="brand-name">SMARTMOVE</div>
                <div class="brand-sub">Activity intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for key, label, icon in NAV_ITEMS:
        if st.button(label, key=f"nav_{key}", icon=icon, width="stretch"):
            st.session_state.page = key
            if st.session_state.tour_on and key in TOUR_PAGES:
                st.session_state.tour_step = TOUR_PAGES.index(key)
            st.rerun()

    st.write("")
    if not st.session_state.tour_on:
        if st.button("Start Defense Tour", key="defense_start", width="stretch"):
            st.session_state.tour_on = True
            st.session_state.tour_step = 0
            st.session_state.page = TOUR_PAGES[0]
            st.rerun()
    else:
        st.caption(f"Defense tour · step {int(st.session_state.tour_step) + 1} of {len(TOUR_PAGES)}")

    st.toggle("Light mode", key="theme_toggle")
    st.markdown(
        "<div class='side-note'>UCI HAR · 561 features · 6 activities<br>"
        "Python · scikit-learn · Streamlit</div>",
        unsafe_allow_html=True,
    )
    if model_ready:
        st.markdown(
            "<div class='pill ok' style='margin-top:10px'>Pipeline loaded</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='pill bad'>Pipeline missing</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="SmartMove | Control Center",
        page_icon=":material/sensors:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _bootstrap_state()
    theme = "light" if st.session_state.theme_toggle else "dark"
    inject_theme(theme)
    active_nav(st.session_state.page)

    with st.sidebar:
        _sidebar(MODEL_PATH.is_file())

    if not MODEL_PATH.is_file():
        st.error("The saved pipeline models/best_model.joblib was not found.")
        st.stop()

    try:
        ctx = _context()
    except Exception as error:
        st.error(f"Project files could not be loaded: {error}")
        st.stop()

    if st.session_state.tour_on:
        render_tour_banner(ctx)

    page = st.session_state.page
    renderer = PAGES.get(page, render_overview)
    renderer(ctx, theme)
    st.caption("Metrics are read from results/*.csv. The classifier uses models/best_model.joblib and does not refit it.")


if __name__ == "__main__":
    main()
