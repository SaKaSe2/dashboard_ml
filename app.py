"""Dashboard Streamlit — Klasifikasi Kelayakan Fisik Shuttlecock Bulutangkis.

Entry point utama yang menyuntikkan tema visual, menampilkan Top Navigation Bar,
dan mengarahkan tampilan ke 6 halaman modular di dalam paket `src/`.
"""

import html

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Shuttlecock QC — Klasifikasi Kelayakan",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from metrics_data import DRIVE_MODEL_FOLDER_URL, LIVE_TEST_VARIANTS  # noqa: E402
from src.pages import (  # noqa: E402
    render_page_benchmark,
    render_page_detail,
    render_page_error_business,
    render_page_live_testing,
    render_page_overview,
    render_page_review_audit,
)
from src.state import (  # noqa: E402
    DATA_DIR,
    MODEL_DIR,
    NAV_PAGES,
    ensure_remote_models_ready,
    get_cached_dataset,
    init_persistent_state,
    scan_model_variants,
)
from src.styles import CUSTOM_CSS  # noqa: E402


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_persistent_state()

    if st.session_state.get("pending_toast"):
        st.toast(st.session_state["pending_toast"])
        st.session_state["pending_toast"] = None

    dfs_side = get_cached_dataset(str(DATA_DIR))
    ensure_remote_models_ready(str(MODEL_DIR))
    variant_status_side = scan_model_variants(str(MODEL_DIR))
    n_orig = len(dfs_side.get("Original", pd.DataFrame()))
    n_models = sum(1 for ok in variant_status_side.values() if ok)
    n_variants = len(LIVE_TEST_VARIANTS)

    d_dot = "green" if n_orig >= 501 else "amber"
    m_dot = "green" if n_models == n_variants else "amber"

    nav_col, stat_col = st.columns([4.8, 1.2], vertical_alignment="center")
    with nav_col:
        page = st.radio(
            "Navigasi",
            NAV_PAGES,
            key="nav_radio",
            horizontal=True,
            label_visibility="collapsed",
        )
    with stat_col:
        st.markdown(
            f'<div class="top-status">'
            f'<span><span class="dot dot-{d_dot}"></span>Data {n_orig}</span>'
            f'<span><span class="dot dot-{m_dot}"></span>Model {n_models}/{n_variants}</span>'
            f'<a href="{html.escape(DRIVE_MODEL_FOLDER_URL)}" target="_blank">Drive Model</a>'
            f"</div>",
            unsafe_allow_html=True,
        )
    st.markdown('<div class="top-divider"></div>', unsafe_allow_html=True)

    routes = {
        NAV_PAGES[0]: render_page_overview,
        NAV_PAGES[1]: render_page_benchmark,
        NAV_PAGES[2]: render_page_detail,
        NAV_PAGES[3]: render_page_live_testing,
        NAV_PAGES[4]: render_page_review_audit,
        NAV_PAGES[5]: render_page_error_business,
    }
    routes.get(page, render_page_overview)()


if __name__ == "__main__":
    main()
