"""Dashboard Streamlit — Klasifikasi Kelayakan Fisik Shuttlecock Bulutangkis.

Mencakup 4 pendekatan pemodelan (Klasik SVM, Deep Learning CNN, Transfer Learning, dan LoRA),
sinkronisasi dataset dari 3 folder Google Drive, visualisasi lengkap, live testing
4 mode input dengan perbandingan 2 model per pendekatan dan disk cache persisten,
state lintas halaman anti-reset, dan modul Uji & Ulasan Prediksi (human-in-the-loop).
"""

import html
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from metrics_data import (
    APPROACH_ORDER,
    CLASS_ORDER,
    CM_LABELS,
    CONFUSION_MATRICES,
    DL_TABLES,
    DRIVE_DATASET_URLS,
    DRIVE_MODEL_FOLDER_ID,
    DRIVE_MODEL_FOLDER_URL,
    EDA_SUMMARY,
    KLASIK_CV_SCORES,
    KLASIK_TABLES,
    LIVE_TEST_CATALOG,
    LIVE_TEST_VARIANTS,
    LORA_ADAPTER_PARAMS,
    LORA_CNN_TABLES,
    LORA_CONFIG,
    LORA_PER_CLASS,
    LORA_PROVENANCE,
    LORA_TL_DELTA,
    LORA_TL_STANDARD_ACC,
    LORA_TL_TABLES,
    TL_TABLES,
    VAL_RATIO,
    compute_error_pairs,
    compute_per_class_metrics,
    get_benchmark_df,
    get_live_variant,
    get_live_variants,
)
from utils_inference import (
    clear_live_cache_history,
    compute_gradcam_overlay,
    compute_image_hash,
    compute_tl_activation_map,
    download_models_from_public_drive,
    get_qc_recommendation,
    load_live_cache_history,
    load_saved_models,       # <-- ditambahkan
    load_variant_bundle,
    predict_variant,
    read_bgr,
    run_custom_preprocessing,
    save_live_cache_entry,
    scan_local_dataset,
    scan_model_variants,
    sync_dataset_from_drive,
)

# ------------------------------------------------------------------------------
# Konfigurasi Halaman & Tema Visual Monochrome Carbon (Clean Engineering UI)
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="Shuttlecock QC — Klasifikasi Kelayakan",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_PAGES = [
    "Ringkasan & Dataset",
    "Perbandingan Model",
    "Evaluasi Detail",
    "Live Testing",
    "Uji & Ulasan",
    "Analisis & QC",
]

LIVE_INPUT_MODES = [
    "Upload Tunggal",
    "Upload Batch",
    "Kamera",
    "Sampel Data Uji",
]

LIVE_APPROACHES = ["Semua Pendekatan"] + list(LIVE_TEST_CATALOG.keys())
LIVE_COMPARE_MODES = ["Semua Model", "Satu Model"]
LIVE_VARIANT_OPTIONS = [v["full_label"] for v in LIVE_TEST_VARIANTS]
LIVE_LABEL_TO_ID = {v["full_label"]: v["variant_id"] for v in LIVE_TEST_VARIANTS}
LIVE_ID_TO_LABEL = {v["variant_id"]: v["full_label"] for v in LIVE_TEST_VARIANTS}
LIVE_DEFAULT_VARIANT = LIVE_TEST_CATALOG[list(LIVE_TEST_CATALOG.keys())[0]][0]["variant_id"]

# Pemetaan nama model pada entri cache lama (sebelum katalog 8 varian) ke variant_id.
LEGACY_MODEL_TO_VARIANT = {
    "Klasik (SVM Canny OvR)": "klasik_canny_ovr_original",
    "Deep Learning (Custom CNN)": "cnn_config4_original",
    "Transfer Learning (ResNet50)": "tl_resnet50_rotate",
}

REVIEW_SOURCES = [
    "Hasil Live Testing",
    "Sampel Data Uji",
    "Upload Baru",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #09090B;
    --sidebar: #111113;
    --surface: #121215;
    --surface-2: #18181B;
    --border: #242429;
    --border-strong: #32323A;
    --fg: #F4F4F5;
    --fg-muted: #A1A1AA;
    --fg-subtle: #71717A;
    --green: #22C55E;
    --amber: #EAB308;
    --red: #EF4444;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg) !important;
    color: var(--fg) !important;
    -webkit-font-smoothing: antialiased;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
    max-width: 1260px;
}

/* Top header bar menyatu tanpa memotong konten */
header[data-testid="stHeader"] {
    background-color: rgba(9, 9, 11, 0.9) !important;
    backdrop-filter: blur(8px);
}

/* Sembunyikan sidebar permanen karena navigasi dipindah ke tombol lingkaran kiri atas */
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="collapsedControl"] {
    display: none !important;
}

/* Tombol lingkaran menu di kiri atas (st.popover) */
div[data-testid="stPopover"] > button {
    width: 38px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    background-color: var(--surface-2) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--fg) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}
div[data-testid="stPopover"] > button:hover {
    background-color: #27272A !important;
    border-color: #52525B !important;
}
div[data-testid="stPopover"] > button p {
    font-size: 1.05rem !important;
    line-height: 1 !important;
    margin: 0 !important;
}
div[data-testid="stPopover"] > button svg {
    display: none !important;
}

.top-crumb {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--fg-subtle);
    padding-bottom: 0.45rem;
}

/* Menu & status di dalam popover lingkaran */
.sb-brand {
    padding: 0 0.25rem 0.75rem 0.25rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.7rem;
}
.sb-title {
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--fg);
}
.sb-meta {
    font-size: 0.73rem;
    color: var(--fg-subtle);
    margin-top: 0.15rem;
    font-variant-numeric: tabular-nums;
}
.sb-section-label {
    font-size: 0.67rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--fg-subtle);
    padding: 0 0.25rem;
    margin-bottom: 0.35rem;
}

div[data-testid="stPopoverBody"] div[role="radiogroup"] {
    gap: 0.12rem;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label {
    background: transparent !important;
    border: none !important;
    border-radius: 6px;
    padding: 0.42rem 0.6rem !important;
    margin-bottom: 0 !important;
    transition: background-color 0.12s ease;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label:hover {
    background-color: #1F1F24 !important;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label:has(input:checked) {
    background-color: #27272A !important;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label p {
    font-size: 0.85rem !important;
    font-weight: 400;
    color: var(--fg-muted) !important;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label:has(input:checked) p {
    font-weight: 600 !important;
    color: var(--fg) !important;
}
div[data-testid="stPopoverBody"] div[role="radiogroup"] label > div:first-child,
div[data-testid="stPopoverBody"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
    width: 0 !important;
    margin: 0 !important;
}

.sb-footer {
    margin-top: 0.9rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--border);
    font-size: 0.78rem;
}
.sb-stat {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.24rem 0.25rem;
    color: var(--fg-subtle);
}
.sb-stat-val {
    font-size: 0.78rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    color: var(--fg-muted);
}
.dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.dot-green { background-color: var(--green); }
.dot-amber { background-color: var(--amber); }
.dot-zinc  { background-color: #52525B; }

/* Bar status ringkas 1 baris untuk Live Testing */
.status-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.15rem;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 0.55rem 0.95rem;
    font-size: 0.82rem;
    color: var(--fg-muted);
    font-variant-numeric: tabular-nums;
}
.status-bar-item {
    display: inline-flex;
    align-items: center;
    white-space: nowrap;
}
.status-bar-val {
    color: var(--fg);
    font-weight: 600;
    margin-left: 0.35rem;
}

/* Page Header ringkas tanpa deskripsi panjang */
.pg-head {
    padding-bottom: 0.8rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.15rem;
}
.pg-crumb {
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--fg-subtle);
    margin-bottom: 0.35rem;
}
.pg-title {
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--fg);
    margin: 0;
    line-height: 1.25;
}
.pg-desc {
    font-size: 0.87rem;
    color: var(--fg-muted);
    margin-top: 0.35rem;
    line-height: 1.5;
    max-width: 780px;
}

/* Strip metrik menyatu (satu kontainer tanpa kotak-kotak terpisah) */
.stat-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}
.stat-cell {
    padding: 0.9rem 1.05rem;
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.stat-cell:last-child {
    border-right: none;
}
.stat-label {
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--fg-subtle);
    margin-bottom: 0.35rem;
}
.stat-value {
    font-size: 1.32rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--fg);
    line-height: 1.2;
}
.stat-note {
    font-size: 0.75rem;
    color: var(--fg-muted);
    margin-top: 0.4rem;
    line-height: 1.35;
}

/* Section Heading sederhana dengan garis pemisah tipis */
.sec-head {
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--fg);
    padding-top: 0.35rem;
    margin-top: 1.35rem;
    margin-bottom: 0.7rem;
}

/* Catatan tipis tanpa kotak penuh */
.note-box {
    border-left: 2px solid var(--border-strong);
    padding: 0.35rem 0 0.35rem 0.85rem;
    color: var(--fg-muted);
    font-size: 0.84rem;
    line-height: 1.55;
    margin: 0.65rem 0 1rem 0;
}
.note-box b {
    color: var(--fg);
    font-weight: 600;
}

/* Kartu hasil prediksi datar & seragam */
.res-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.55rem;
}
.res-model {
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--fg-subtle);
}
.res-label {
    font-size: 1.25rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--fg);
    margin: 0.25rem 0 0.2rem 0;
}
.res-meta {
    font-size: 0.77rem;
    font-variant-numeric: tabular-nums;
    color: var(--fg-muted);
}
.res-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    margin: 0.35rem 0 0.35rem 0;
}
.res-badge {
    font-size: 0.68rem;
    font-weight: 500;
    padding: 0.1rem 0.42rem;
    border-radius: 4px;
    border: 1px solid var(--border-strong);
    color: var(--fg);
    background-color: var(--surface-2);
    white-space: nowrap;
}
.res-badge-green {
    border-color: rgba(34, 197, 94, 0.45);
    color: #86EFAC;
}
.res-badge-amber {
    border-color: rgba(234, 179, 8, 0.45);
    color: #FDE68A;
}

/* Sejajarkan seluruh baris kontrol horizontal */
div[data-testid="stHorizontalBlock"] {
    align-items: flex-end;
}

/* Segmented radio horizontal */
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 0.2rem 0.3rem;
    gap: 0.2rem;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label {
    border-radius: 5px;
    padding: 0.32rem 0.7rem !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) {
    background-color: #27272A !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label p {
    font-size: 0.84rem !important;
    color: var(--fg-muted) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) p {
    color: var(--fg) !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label > div:first-child,
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
    width: 0 !important;
    margin: 0 !important;
}

/* Native widgets */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    padding: 0.48rem 0.9rem;
    color: var(--fg-subtle);
    font-weight: 500;
    font-size: 0.86rem;
}
.stTabs [aria-selected="true"] {
    color: var(--fg) !important;
    font-weight: 600;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #F4F4F5 !important;
    height: 2px !important;
}
div[data-testid="stExpander"] {
    background-color: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
div[data-testid="stForm"] {
    background-color: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 1rem 1.1rem !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
}

span[data-baseweb="tag"] {
    background-color: #27272A !important;
    border: 1px solid #3F3F46 !important;
    color: #F4F4F5 !important;
    border-radius: 5px !important;
}

.stButton > button,
.stDownloadButton > button,
.stLinkButton > a,
div[data-testid="stFormSubmitButton"] > button {
    border-radius: 7px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    background-color: var(--surface-2) !important;
    color: var(--fg) !important;
    border: 1px solid var(--border-strong) !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stLinkButton > a:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #27272A !important;
    border-color: #52525B !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primaryFormSubmit"] {
    background-color: #FAFAFA !important;
    color: #09090B !important;
    border: 1px solid #FAFAFA !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background-color: #E4E4E7 !important;
    color: #09090B !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p,
div[data-testid="stFormSubmitButton"] > button[kind="primary"] p,
div[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primaryFormSubmit"] p {
    color: #09090B !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(crumb, title, description=""):
    st.markdown(
        f"""
        <div class="pg-head">
            <h1 class="pg-title">{html.escape(title)}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_strip(items):
    """Render strip metrik menyatu dalam satu kontainer berpemisah vertikal tipis."""
    cells_html = []
    for item in items:
        dot_color = item.get("dot")
        dot_html = f'<span class="dot dot-{dot_color}"></span>' if dot_color else ""
        cells_html.append(
            f'<div class="stat-cell">'
            f'<div class="stat-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="stat-value">{html.escape(str(item["value"]))}</div>'
            f'<div class="stat-note">{dot_html}{html.escape(str(item["note"]))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="stat-strip">{"".join(cells_html)}</div>', unsafe_allow_html=True)


def fmt_pct(value, digits=2):
    """Format rasio 0-1 menjadi persentase bergaya Indonesia (koma desimal), mis. 0.7624 -> '76,24%'."""
    return f"{float(value) * 100:.{digits}f}%".replace(".", ",")


def fmt_seconds(value, digits=2):
    """Format durasi detik dengan koma desimal, mis. 10.83 -> '10,83'."""
    return f"{float(value):.{digits}f}".replace(".", ",")


def pick_benchmark(df_bench, pendekatan, dataset=None):
    """Ambil baris benchmark dengan akurasi tertinggi untuk satu pendekatan (opsional: satu skema dataset)."""
    subset = df_bench[df_bench["Pendekatan"] == pendekatan]
    if dataset is not None:
        subset = subset[subset["Dataset"] == dataset]
    if subset.empty:
        raise ValueError(f"Baris benchmark tidak tersedia untuk {pendekatan} / {dataset}")
    return subset.sort_values("Accuracy", ascending=False).iloc[0]


def layak_metric_range():
    """Rentang Precision & Specificity kelas Layak dari seluruh confusion matrix (dihitung dari data)."""
    idx_layak = CM_LABELS.index("Layak")
    precisions, specificities = [], []
    for per_dataset in CONFUSION_MATRICES.values():
        for info in per_dataset.values():
            cm = info["matrix"]
            total = sum(sum(row) for row in cm)
            tp = cm[idx_layak][idx_layak]
            fp = sum(cm[r][idx_layak] for r in range(len(cm))) - tp
            fn = sum(cm[idx_layak]) - tp
            tn = total - tp - fp - fn
            if tp + fp:
                precisions.append(tp / (tp + fp))
            if tn + fp:
                specificities.append(tn / (tn + fp))
    return min(precisions), max(precisions), min(specificities), max(specificities)


def render_section_head(text):
    st.markdown(f'<div class="sec-head">{html.escape(text)}</div>', unsafe_allow_html=True)


def resolve_default_paths():
    """Tentukan direktori dataset, model, dan log ulasan secara otomatis (Colab atau lokal)."""
    env_data = os.environ.get("SHUTTLECOCK_DATA_DIR")
    env_model = os.environ.get("SHUTTLECOCK_MODEL_DIR")

    if env_data:
        data_dir = Path(env_data)
    elif Path("/content/dataset_shuttlecock").exists():
        data_dir = Path("/content/dataset_shuttlecock")
    elif Path("/content/dataset_dl").exists():
        data_dir = Path("/content/dataset_dl")
    else:
        data_dir = Path.cwd() / "dataset_shuttlecock"

    if env_model:
        model_dir = Path(env_model)
    elif Path("/content/saved_models").exists():
        model_dir = Path("/content/saved_models")
    else:
        model_dir = Path.cwd() / "saved_models"

    review_log = model_dir / "review_log.csv"
    return data_dir, model_dir, review_log


DATA_DIR, MODEL_DIR, REVIEW_LOG_PATH = resolve_default_paths()

# Palet grafik yang tenang, dewasa, dan kontras tanpa warna neon
COLOR_MAP = {
    "Layak": "#22C55E",
    "Cukup Layak": "#EAB308",
    "Tidak Layak": "#EF4444",
    "Klasik (SVM)": "#A1A1AA",
    "Deep Learning (CNN)": "#22C55E",
    "Transfer Learning": "#F59E0B",
    "LoRA": "#60A5FA",
}


# ------------------------------------------------------------------------------
# State Persisten Lintas Halaman (Anti-Reset Saat Pindah Halaman)
# ------------------------------------------------------------------------------

def safe_index(options, value, default=0):
    try:
        return options.index(value)
    except ValueError:
        return default


def init_persistent_state():
    """Inisialisasi state lintas halaman dan muat cache riwayat pengujian dari disk."""
    defaults = {
        "nav_radio": NAV_PAGES[0],
        "pending_toast": None,
        "p_eda_cls": CLASS_ORDER[0],
        "p_eda_idx": 0,
        "p_clahe_clip": 2.0,
        "p_blur_k": 3,
        "p_canny_lo": 0.66,
        "p_canny_hi": 1.33,
        "p_bench_app": "Semua Pendekatan",
        "p_bench_variant": "Semua Varian",
        "p_bench_metric": "Accuracy",
        "p_det_k_ds": "Original",
        "p_det_k_norm": False,
        "p_det_dl_ds": "Original",
        "p_det_dl_norm": False,
        "p_det_tl_ds": "Original",
        "p_det_tl_norm": False,
        "p_det_lora_ds": "Original",
        "p_live_mode": LIVE_INPUT_MODES[0],
        "p_live_approach": LIVE_APPROACHES[0],
        "p_live_compare": LIVE_COMPARE_MODES[0],
        "p_live_single": LIVE_DEFAULT_VARIANT,
        "p_live_threshold": 65,
        "p_batch_variant": LIVE_DEFAULT_VARIANT,
        "p_batch_df": None,
        "p_active_live_id": None,
        "p_sample_idx": 0,
        "p_last_single_sig": None,
        "p_last_cam_sig": None,
        "p_rev_src": REVIEW_SOURCES[0],
        "p_rev_live_id": None,
        "p_rev_variant": LIVE_DEFAULT_VARIANT,
        "p_audit_idx": 0,
        "p_blind_mode": False,
        "p_rev_upload_id": None,
        "p_last_rev_up_sig": None,
        "p_err_app": "Deep Learning (CNN)",
        "p_err_ds": "Original",
        "p_sim_model": "Deep Learning (CNN)",
        "pred_cache": {},
        "xai_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "live_history" not in st.session_state:
        hist = load_live_cache_history(MODEL_DIR)
        st.session_state["live_history"] = hist
        if hist and st.session_state["p_active_live_id"] is None:
            st.session_state["p_active_live_id"] = hist[0]["id"]
        if hist and st.session_state["p_rev_live_id"] is None:
            st.session_state["p_rev_live_id"] = hist[0]["id"]


def go_to_review_for_entry(entry_id):
    """Callback navigasi 1-klik dari Live Testing langsung ke Uji & Ulasan dengan foto terpilih."""
    st.session_state["nav_radio"] = NAV_PAGES[4]
    st.session_state["p_rev_src"] = "Hasil Live Testing"
    st.session_state["p_rev_live_id"] = entry_id


def select_cached_live_entry(entry_id):
    """Callback untuk membuka kembali foto dari riwayat cache di halaman Live Testing."""
    st.session_state["p_active_live_id"] = entry_id
    st.session_state["p_live_mode"] = "Upload Tunggal"


def get_history_entry_by_id(entry_id):
    hist = st.session_state.get("live_history", [])
    if not hist:
        return None
    if entry_id is not None:
        for item in hist:
            if item["id"] == entry_id:
                return item
    return hist[0]


# ------------------------------------------------------------------------------
# Helper Caching Data, Model, Inferensi & Tema Plotly Netral
# ------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Menyiapkan artefak model dari Google Drive...")
def ensure_remote_models_ready(model_dir_str):
    """Unduh otomatis artefak model dari Drive publik saat berjalan di cloud (Hugging Face Spaces)."""
    if os.environ.get("SHUTTLECOCK_AUTO_SYNC_MODELS") != "1":
        return []
    mdir = Path(model_dir_str)
    required = ["svm_best.joblib", "cnn_best.keras", "cnn_norm_stats.npz", "tl_best.keras"]
    if all((mdir / fname).exists() and (mdir / fname).stat().st_size >= 64 for fname in required):
        return []
    return download_models_from_public_drive(mdir, DRIVE_MODEL_FOLDER_ID)


@st.cache_resource(show_spinner=False)
def get_cached_models(model_dir_str):
    ensure_remote_models_ready(model_dir_str)
    return load_saved_models(model_dir_str)


@st.cache_data(show_spinner=False)
def get_cached_dataset(data_dir_str):
    return scan_local_dataset(data_dir_str)


@st.cache_data(show_spinner=False)
def get_test_split_df(data_dir_str):
    """Ambil 101 sampel data uji Original persis dengan split SEED=42 di notebook."""
    dfs = scan_local_dataset(data_dir_str)
    df_orig = dfs.get("Original", pd.DataFrame())
    if len(df_orig) < 20:
        return pd.DataFrame()
    le = LabelEncoder().fit(CLASS_ORDER)
    y = le.transform(df_orig["target"])
    idx = np.arange(len(df_orig))
    _, idx_te = train_test_split(idx, test_size=0.20, stratify=y, random_state=42)
    return df_orig.iloc[idx_te].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def compute_brightness_contrast_sample(data_dir_str, max_per_class=20):
    """Hitung distribusi kecerahan dan kontras citra mentah secara paralel & cepat."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageOps

    dfs = scan_local_dataset(data_dir_str)
    df_orig = dfs.get("Original", pd.DataFrame())
    if df_orig.empty:
        return pd.DataFrame()

    tasks = []
    for cls_lbl in CLASS_ORDER:
        sub = df_orig[df_orig["target"] == cls_lbl].head(max_per_class)
        for _, r in sub.iterrows():
            tasks.append((cls_lbl, r["path"]))

    def _calc(args):
        cls_lbl, p = args
        try:
            im = Image.open(p)
            im = ImageOps.exif_transpose(im).convert("L")
            im.thumbnail((256, 256))
            arr = np.asarray(im, dtype=np.float32)
            return {"Kelas": cls_lbl, "Brightness": float(arr.mean()), "Contrast": float(arr.std())}
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = [res for res in ex.map(_calc, tasks) if res is not None]
    return pd.DataFrame(results)


def load_json_if_exists(path):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def apply_chart_theme(fig, height=360):
    """Terapkan tema netral carbon pada seluruh grafik Plotly agar menyatu dengan kanvas."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121215",
        plot_bgcolor="#121215",
        font={"family": "Inter, sans-serif", "color": "#D4D4D8", "size": 12},
        title={"font": {"size": 13.5, "color": "#F4F4F5"}, "x": 0.02, "xanchor": "left"},
        legend={
            "bgcolor": "rgba(18, 18, 21, 0.85)",
            "borderwidth": 0,
            "font": {"size": 11, "color": "#A1A1AA"},
        },
        hoverlabel={"bgcolor": "#18181B", "bordercolor": "#3F3F46", "font": {"color": "#F4F4F5"}},
        height=height,
        margin={"l": 44, "r": 22, "t": 50, "b": 40},
    )
    fig.update_xaxes(gridcolor="rgba(255, 255, 255, 0.06)", zerolinecolor="rgba(255, 255, 255, 0.12)")
    fig.update_yaxes(gridcolor="rgba(255, 255, 255, 0.06)", zerolinecolor="rgba(255, 255, 255, 0.12)")
    return fig


def make_cm_heatmap(cm_matrix, title, normalize=False):
    """Bangun heatmap Confusion Matrix monokrom-emerald yang bersih dan mudah dibaca."""
    arr = np.array(cm_matrix, dtype=float)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        disp = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums != 0)
        text_vals = [[f"{v * 100:.1f}%" for v in row] for row in disp]
        colorscale = [[0.0, "#18181B"], [0.55, "#166534"], [1.0, "#22C55E"]]
        zmax = 1.0
    else:
        disp = arr
        text_vals = [[f"{int(v)}" for v in row] for row in disp]
        colorscale = [[0.0, "#18181B"], [0.55, "#3F3F46"], [1.0, "#E4E4E7"]]
        zmax = float(arr.max()) if arr.max() > 0 else 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=disp,
            x=CM_LABELS,
            y=CM_LABELS,
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 14, "family": "Inter, sans-serif"},
            colorscale=colorscale,
            zmin=0,
            zmax=zmax,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Nilai: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Prediksi",
        yaxis_title="Aktual",
        yaxis={"autorange": "reversed"},
    )
    return apply_chart_theme(fig, height=370)


def make_learning_curve_fig(history_dict, title_prefix):
    epochs = list(range(1, len(history_dict.get("accuracy", [])) + 1))
    c1, c2 = st.columns(2)
    with c1:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(x=epochs, y=history_dict.get("accuracy", []), mode="lines+markers", name="Train", line={"color": "#A1A1AA", "width": 2}))
        fig_acc.add_trace(go.Scatter(x=epochs, y=history_dict.get("val_accuracy", []), mode="lines+markers", name="Validasi", line={"color": "#22C55E", "width": 2.4}))
        fig_acc.update_layout(title=f"Akurasi per Epoch — {title_prefix}", xaxis_title="Epoch", yaxis_title="Accuracy", yaxis_range=[0, 1.05])
        st.plotly_chart(apply_chart_theme(fig_acc, height=330), width="stretch")
    with c2:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs, y=history_dict.get("loss", []), mode="lines+markers", name="Train", line={"color": "#A1A1AA", "width": 2}))
        fig_loss.add_trace(go.Scatter(x=epochs, y=history_dict.get("val_loss", []), mode="lines+markers", name="Validasi", line={"color": "#F59E0B", "width": 2.4}))
        fig_loss.update_layout(title=f"Loss per Epoch — {title_prefix}", xaxis_title="Epoch", yaxis_title="Cross-Entropy Loss")
        st.plotly_chart(apply_chart_theme(fig_loss, height=330), width="stretch")


def resolve_variant_ids(approach, compare_mode, single_variant_id):
    """Tentukan daftar variant_id yang dijalankan Live Testing (semua model atau satu model)."""
    if approach == "Semua Pendekatan":
        if compare_mode == "Satu Model":
            all_ids = [v["variant_id"] for v in LIVE_TEST_VARIANTS]
            return [single_variant_id if single_variant_id in all_ids else all_ids[0]]
        return [v["variant_id"] for v in LIVE_TEST_VARIANTS]

    variants = LIVE_TEST_CATALOG.get(approach, [])
    if not variants:
        return []
    if compare_mode == "Satu Model":
        ids = [v["variant_id"] for v in variants]
        return [single_variant_id if single_variant_id in ids else ids[0]]
    return [v["variant_id"] for v in variants]


def _xai_label_for_kind(kind, label):
    if kind == "cnn":
        return f"Grad-CAM (CNN · {label})"
    if kind == "tl":
        return f"Grad-CAM (TL · {label})"
    if kind == "cnn_lora":
        return f"Grad-CAM (CNN+LoRA · {label})"
    if kind == "tl_lora":
        return f"Grad-CAM (TL+LoRA · {label})"
    return "HOG (SVM)"


def run_predictions_cached(img_bgr, models_bundle, variant_ids):
    """Jalankan inferensi ter-cache untuk daftar variant_id (hasil berurutan sesuai permintaan)."""
    if isinstance(variant_ids, str):
        variant_ids = [variant_ids]
    img_hash = compute_image_hash(img_bgr)
    pred_cache = st.session_state["pred_cache"]
    xai_cache = st.session_state["xai_cache"]
    bundles = models_bundle.get("variants", {})

    outputs = []
    for vid in variant_ids:
        bundle = bundles.get(vid)
        if bundle is None:
            continue
        ckey = (img_hash, vid)
        if ckey not in pred_cache:
            res = predict_variant(img_bgr, bundle)
            spec = bundle["spec"]
            if spec["kind"] != "svm":
                cam = compute_gradcam_overlay(
                    img_bgr, bundle["model"], res["input_tensor"], res["pred_index"]
                )
                if cam is None and spec["kind"] in ("tl", "tl_lora"):
                    cam = compute_tl_activation_map(img_bgr, bundle["model"], res["input_tensor"])
                if cam is not None:
                    xai_cache[(img_hash, vid)] = (
                        cam,
                        _xai_label_for_kind(spec["kind"], spec["label"]),
                    )
            pred_cache[ckey] = {k: v for k, v in res.items() if k != "input_tensor"}
        outputs.append(pred_cache[ckey])
    return outputs, img_hash


def execute_and_cache_live_test(
    img_bgr, img_name, source_mode, models_bundle, variant_ids, actual_label=None
):
    preds, img_hash = run_predictions_cached(img_bgr, models_bundle, variant_ids)
    if not preds:
        return None, [], img_hash
    entry, updated_hist = save_live_cache_entry(
        model_dir=MODEL_DIR,
        img_bgr=img_bgr,
        filename=img_name,
        source_mode=source_mode,
        preds=preds,
        actual_label=actual_label,
    )
    st.session_state["live_history"] = updated_hist
    st.session_state["p_active_live_id"] = entry["id"]
    st.session_state["p_rev_live_id"] = entry["id"]
    return entry, preds, img_hash


def load_review_log():
    if "review_records" not in st.session_state:
        if REVIEW_LOG_PATH.exists():
            try:
                st.session_state["review_records"] = pd.read_csv(REVIEW_LOG_PATH).to_dict("records")
            except Exception:
                st.session_state["review_records"] = []
        else:
            st.session_state["review_records"] = []
    return st.session_state["review_records"]


def save_review_record(record):
    records = load_review_log()
    records.append(record)
    st.session_state["review_records"] = records
    try:
        REVIEW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(REVIEW_LOG_PATH, index=False)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------
# Halaman 1: Ringkasan & Dataset
# ------------------------------------------------------------------------------

def render_page_overview():
    render_page_header(
        "Shuttlecock QC / Ringkasan",
        "Ringkasan & Eksplorasi Dataset",
        "Klasifikasi kelayakan fisik shuttlecock pada 3 versi dataset (Original, Flip, Rotate).",
    )

    eda = EDA_SUMMARY
    kelas = eda["classes_count"]
    df_bench = get_benchmark_df()
    best_overall = df_bench.sort_values("Accuracy", ascending=False).iloc[0]
    render_stat_strip([
        {
            "label": "Dataset per Versi",
            "value": f'{eda["total_images"]} citra',
            "note": f'{eda["total_images"] * 3} total (Ori, Flip, Rotate)',
        },
        {
            "label": "Distribusi Kelas",
            "value": f'{kelas["Layak"]} / {kelas["Cukup Layak"]} / {kelas["Tidak Layak"]}',
            "note": "Layak / Cukup / Tidak Layak",
            "dot": "green",
        },
        {
            "label": "Split Train / Test",
            "value": f'{eda["train_count"]} / {eda["test_count"]}',
            "note": f'Stratified {int(eda["train_ratio"] * 100)}:{int(eda["test_ratio"] * 100)} (SEED 42)',
        },
        {
            "label": "Akurasi Tertinggi",
            "value": fmt_pct(best_overall["Accuracy"]),
            "note": f'{best_overall["Model Terbaik"]} ({best_overall["Dataset"]})',
            "dot": "green",
        },
    ])

    render_section_head("Status Dataset Google Drive")
    dfs = get_cached_dataset(str(DATA_DIR))
    status_rows = []
    for ver in ["Original", "Flip", "Rotate"]:
        df_v = dfs.get(ver, pd.DataFrame())
        cnt_b = int((df_v["kelas_dataset"] == "Bagus").sum()) if not df_v.empty else 0
        cnt_s = int((df_v["kelas_dataset"] == "Sedang").sum()) if not df_v.empty else 0
        cnt_r = int((df_v["kelas_dataset"] == "Rusak").sum()) if not df_v.empty else 0
        status_rows.append({
            "Versi Dataset": ver,
            "Bagus (Layak)": cnt_b,
            "Sedang (Cukup Layak)": cnt_s,
            "Rusak (Tidak Layak)": cnt_r,
            "Total Siap Lokal": len(df_v),
        })
    st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

    with st.expander("Sinkronkan atau Tambah Dataset dari Folder Google Drive", expanded=False):
        st.caption(
            "Link folder Drive publik berisi subfolder Bagus, Sedang, Rusak. File yang sudah ada di lokal dilewati otomatis."
        )
        c_u1, c_u2, c_u3 = st.columns(3)
        url_orig = c_u1.text_input("Folder Original", value=DRIVE_DATASET_URLS["Original"])
        url_flip = c_u2.text_input("Folder Flip", value=DRIVE_DATASET_URLS["Flip"])
        url_rot = c_u3.text_input("Folder Rotate", value=DRIVE_DATASET_URLS["Rotate"])
        selected_vers = st.multiselect(
            "Versi yang disinkronkan",
            ["Original", "Flip", "Rotate"],
            default=["Original", "Flip", "Rotate"],
        )
        if st.button("Sinkronkan Dataset", type="primary"):
            if not selected_vers:
                st.warning("Pilih minimal satu versi dataset.")
            else:
                log_box = st.empty()
                logs = []

                def _cb(msg):
                    logs.append(msg)
                    log_box.code("\n".join(logs[-12:]))

                with st.spinner("Mengunduh daftar dan file citra dari Google Drive..."):
                    sync_dataset_from_drive(
                        data_root=DATA_DIR,
                        folder_ids={"Original": url_orig, "Flip": url_flip, "Rotate": url_rot},
                        versions=selected_vers,
                        progress_callback=_cb,
                    )
                get_cached_dataset.clear()
                get_test_split_df.clear()
                compute_brightness_contrast_sample.clear()
                st.session_state["pending_toast"] = "Sinkronisasi dataset Google Drive selesai."
                st.rerun()

    render_section_head("Eksplorasi Data (EDA)")
    col_eda1, col_eda2 = st.columns(2)

    with col_eda1:
        split_df = pd.DataFrame([
            {"Kelas": k, "Subset": "Train (80%)", "Jumlah": EDA_SUMMARY["train_dist"][k]} for k in CLASS_ORDER
        ] + [
            {"Kelas": k, "Subset": "Test (20%)", "Jumlah": EDA_SUMMARY["test_dist"][k]} for k in CLASS_ORDER
        ])
        fig_split = px.bar(
            split_df,
            x="Kelas",
            y="Jumlah",
            color="Subset",
            barmode="stack",
            text="Jumlah",
            title="Distribusi Train dan Test per Kelas (N = 501)",
            color_discrete_sequence=["#3F3F46", "#D4D4D8"],
        )
        st.plotly_chart(apply_chart_theme(fig_split, height=340), width="stretch")

    with col_eda2:
        ext_df = pd.DataFrame(EDA_SUMMARY["extension_by_class"]).melt(
            id_vars="Kelas", value_vars=[".jpg", ".heic", ".heif"], var_name="Format", value_name="Jumlah"
        )
        fig_ext = px.bar(
            ext_df,
            x="Kelas",
            y="Jumlah",
            color="Format",
            barmode="stack",
            text="Jumlah",
            title="Komposisi Ekstensi Citra Mentah per Kelas",
            color_discrete_sequence=["#22C55E", "#A1A1AA", "#52525B"],
        )
        st.plotly_chart(apply_chart_theme(fig_ext, height=340), width="stretch")

    col_eda3, col_eda4 = st.columns(2)
    with col_eda3:
        res_df = pd.DataFrame(EDA_SUMMARY["top_resolutions"])
        fig_res = px.bar(
            res_df,
            x="Resolusi",
            y="Jumlah",
            text="Jumlah",
            title="Resolusi Citra Mentah Terbanyak",
            color_discrete_sequence=["#71717A"],
        )
        st.plotly_chart(apply_chart_theme(fig_res, height=320), width="stretch")

    with col_eda4:
        st.caption("Statistik Dimensi dan Pencahayaan Citra Mentah (N = 501)")
        st.dataframe(pd.DataFrame(EDA_SUMMARY["raw_stats"]), width="stretch", hide_index=True)

    bc_df = compute_brightness_contrast_sample(str(DATA_DIR))
    if not bc_df.empty:
        bc1, bc2 = st.columns(2)
        with bc1:
            fig_b = px.box(
                bc_df, x="Kelas", y="Brightness", color="Kelas", color_discrete_map=COLOR_MAP,
                title="Distribusi Kecerahan (Brightness) per Kelas",
            )
            fig_b.update_layout(showlegend=False)
            st.plotly_chart(apply_chart_theme(fig_b, height=310), width="stretch")
        with bc2:
            fig_c = px.box(
                bc_df, x="Kelas", y="Contrast", color="Kelas", color_discrete_map=COLOR_MAP,
                title="Distribusi Kontras (Std Intensitas) per Kelas",
            )
            fig_c.update_layout(showlegend=False)
            st.plotly_chart(apply_chart_theme(fig_c, height=310), width="stretch")

    render_section_head("Galeri Augmentasi & Simulasi Preprocessing")
    df_orig = dfs.get("Original", pd.DataFrame())
    if not df_orig.empty:
        g1, g2 = st.columns([1, 2])
        cls_pick = g1.selectbox("Kelas Sampel", CLASS_ORDER, index=safe_index(CLASS_ORDER, st.session_state["p_eda_cls"]))
        st.session_state["p_eda_cls"] = cls_pick
        sub_orig = df_orig[df_orig["target"] == cls_pick].reset_index(drop=True)
        max_idx = max(0, len(sub_orig) - 1)
        idx_pick = g2.slider("Indeks Citra", 0, max_idx, min(int(st.session_state["p_eda_idx"]), max_idx))
        st.session_state["p_eda_idx"] = idx_pick
        row_sel = sub_orig.iloc[idx_pick]

        st.caption(f"Sampel aktif: {row_sel['filename']} ({cls_pick})")
        c_v1, c_v2, c_v3 = st.columns(3)
        for col_v, ver in zip([c_v1, c_v2, c_v3], ["Original", "Flip", "Rotate"]):
            df_ver = dfs.get(ver, pd.DataFrame())
            match = df_ver[(df_ver["kelas_dataset"] == row_sel["kelas_dataset"]) & (df_ver["stem"] == row_sel["stem"])] if not df_ver.empty else pd.DataFrame()
            if not match.empty:
                im_bgr = read_bgr(match.iloc[0]["path"])
                if im_bgr is not None:
                    im_rgb = cv2.resize(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB), (256, 256))
                    col_v.image(im_rgb, caption=f"{ver} — {match.iloc[0]['filename']}", width="stretch")
            else:
                col_v.info(f"Versi {ver} belum tersedia di lokal.")

        st.caption("Ubah parameter di bawah untuk melihat pengaruhnya ke deteksi tepi dan HOG:")
        p1, p2, p3, p4 = st.columns(4)
        clahe_clip = p1.slider("CLAHE clipLimit", 1.0, 5.0, float(st.session_state["p_clahe_clip"]), 0.5)
        blur_k = p2.select_slider("Gaussian Blur", options=[1, 3, 5, 7], value=int(st.session_state["p_blur_k"]))
        canny_lo = p3.slider("Canny Low Ratio", 0.2, 1.0, float(st.session_state["p_canny_lo"]), 0.05)
        canny_hi = p4.slider("Canny High Ratio", 1.0, 2.0, float(st.session_state["p_canny_hi"]), 0.05)
        st.session_state["p_clahe_clip"] = clahe_clip
        st.session_state["p_blur_k"] = blur_k
        st.session_state["p_canny_lo"] = canny_lo
        st.session_state["p_canny_hi"] = canny_hi

        raw_bgr = read_bgr(row_sel["path"])
        if raw_bgr is not None:
            prep_out = run_custom_preprocessing(
                raw_bgr, clahe_clip=clahe_clip, blur_ksize=blur_k, low_ratio=canny_lo, high_ratio=canny_hi
            )
            ic = st.columns(5)
            ic[0].image(prep_out["rgb"], caption="Asli (128x128)", width="stretch")
            ic[1].image(prep_out["gray_clahe"], caption="Grayscale + CLAHE", width="stretch")
            ic[2].image(prep_out["sobel"], caption="Sobel", width="stretch")
            ic[3].image(prep_out["canny"], caption="Canny", width="stretch")
            ic[4].image(prep_out["hog_vis"], caption="HOG", width="stretch")

            hist_df = pd.DataFrame({
                "Bin": [f"{i * 16}-{(i + 1) * 16 - 1}" for i in range(16)],
                "Proporsi": prep_out["hist_16"],
            })
            fig_h = px.bar(
                hist_df, x="Bin", y="Proporsi",
                title="Histogram Derajat Keabuan 16-Bin (Setelah CLAHE)",
                color_discrete_sequence=["#A1A1AA"],
            )
            st.plotly_chart(apply_chart_theme(fig_h, height=260), width="stretch")
    else:
        st.info("Dataset lokal belum ditemukan. Gunakan panel Sinkronkan Dataset dari Google Drive di atas.")


# ------------------------------------------------------------------------------
# Halaman 2: Perbandingan Model
# ------------------------------------------------------------------------------

def _radar_specificity(approach, dataset):
    """Specificity makro untuk radar benchmark; LoRA memakai tabel per kelas karena CM lengkap tidak tersedia."""
    if approach == "LoRA":
        for sub in ("TL+LoRA", "CNN+LoRA"):
            info = LORA_PER_CLASS.get(sub, {}).get(dataset)
            if info is not None:
                return float(info["macro"]["Specificity"])
        return float("nan")
    cm_mat = CONFUSION_MATRICES[approach][dataset]["matrix"]
    return float(compute_per_class_metrics(cm_mat)["Specificity"].mean())


def _get_approach_variant_df(approach):
    """Susun DataFrame seluruh varian model pada satu pendekatan melintasi 3 skema dataset."""
    rows = []
    if approach == "Klasik (SVM)":
        for ds in ("Original", "Flip", "Rotate"):
            for r in KLASIK_TABLES[ds]:
                rows.append({
                    "Dataset": ds,
                    "Varian": f"{r['Filter']} + {r['Strategi']}",
                    "Konfigurasi": f"{r['Kernel'].upper()} C={r['Best C']} · PCA {r['PCA Comps']}",
                    "Accuracy": r["Accuracy"],
                    "Precision (macro)": r["Precision (macro)"],
                    "Recall (macro)": r["Recall (macro)"],
                    "F1 (macro)": r["F1 (macro)"],
                    "Waktu (s)": r["Waktu (s)"],
                })
    elif approach == "Deep Learning (CNN)":
        for ds in ("Original", "Flip", "Rotate"):
            for r in DL_TABLES[ds]:
                short_cfg = r["Konfigurasi"].split(" (")[0]
                rows.append({
                    "Dataset": ds,
                    "Varian": short_cfg,
                    "Konfigurasi": f"{r['Optimizer']} LR={r['Learning Rate']} BS={r['Batch Size']}",
                    "Accuracy": r["Accuracy"],
                    "Precision (macro)": r["Precision (macro)"],
                    "Recall (macro)": r["Recall (macro)"],
                    "F1 (macro)": r["F1 (macro)"],
                    "Waktu (s)": r["Waktu (s)"],
                })
    elif approach == "Transfer Learning":
        for ds in ("Original", "Flip", "Rotate"):
            for r in TL_TABLES[ds]:
                rows.append({
                    "Dataset": ds,
                    "Varian": r["Arsitektur"],
                    "Konfigurasi": f"{r['Optimizer']} LR={r['Learning Rate']} Drop={r['Dropout']}",
                    "Accuracy": r["Accuracy"],
                    "Precision (macro)": r["Precision (macro)"],
                    "Recall (macro)": r["Recall (macro)"],
                    "F1 (macro)": r["F1 (macro)"],
                    "Waktu (s)": r["Waktu (s)"],
                })
    else:
        for ds in ("Original", "Flip", "Rotate"):
            for r in LORA_CNN_TABLES[ds]:
                rows.append({
                    "Dataset": ds,
                    "Varian": "CNN + LoRA",
                    "Konfigurasi": r["Basis"],
                    "Accuracy": r["Accuracy"],
                    "Precision (macro)": r["Precision (macro)"],
                    "Recall (macro)": r["Recall (macro)"],
                    "F1 (macro)": r["F1 (macro)"],
                    "Waktu (s)": r["Waktu (s)"],
                })
            for r in LORA_TL_TABLES[ds]:
                rows.append({
                    "Dataset": ds,
                    "Varian": f"{r['Arsitektur']} + LoRA",
                    "Konfigurasi": f"r=8 alpha=16 · Epoch {r['Best Epoch']}",
                    "Accuracy": r["Accuracy"],
                    "Precision (macro)": r["Precision (macro)"],
                    "Recall (macro)": r["Recall (macro)"],
                    "F1 (macro)": r["F1 (macro)"],
                    "Waktu (s)": r["Waktu (s)"],
                })
    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out["Dataset"] = pd.Categorical(df_out["Dataset"], categories=["Original", "Flip", "Rotate"], ordered=True)
    return df_out


def render_page_benchmark():
    render_page_header(
        "Shuttlecock QC / Perbandingan Model",
        "Perbandingan Performa Model",
        "Perbandingan seluruh pendekatan dan varian pada 101 data uji Original lintas 3 dataset (Original, Flip, Rotate).",
    )
    df_bench = get_benchmark_df()

    best_all = df_bench.sort_values("Accuracy", ascending=False).iloc[0]
    best_tl = pick_benchmark(df_bench, "Transfer Learning")
    best_lora = pick_benchmark(df_bench, "LoRA")
    fastest_kl = df_bench[df_bench["Pendekatan"] == "Klasik (SVM)"].sort_values("Waktu (s)").iloc[0]
    render_stat_strip([
        {
            "label": "Tertinggi Keseluruhan",
            "value": fmt_pct(best_all["Accuracy"]),
            "note": f'{best_all["Model Terbaik"]} ({best_all["Dataset"]})',
            "dot": "green",
        },
        {
            "label": "Terbaik Transfer Learning",
            "value": fmt_pct(best_tl["Accuracy"]),
            "note": f'{best_tl["Model Terbaik"]} ({best_tl["Dataset"]})',
            "dot": "amber",
        },
        {
            "label": "Terbaik LoRA",
            "value": fmt_pct(best_lora["Accuracy"]),
            "note": f'{best_lora["Model Terbaik"]} ({best_lora["Dataset"]})',
            "dot": "green",
        },
        {
            "label": "Klasik Tercepat",
            "value": fmt_pct(fastest_kl["Accuracy"]),
            "note": f'{fastest_kl["Model Terbaik"]} · {fmt_seconds(fastest_kl["Waktu (s)"])} dtk',
            "dot": "zinc",
        },
    ])

    app_opts = ["Semua Pendekatan"] + list(APPROACH_ORDER)
    met_opts = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]

    f1, f2, f3 = st.columns([1.2, 1.3, 1.0])
    app_pick = f1.selectbox("Pendekatan", app_opts, index=safe_index(app_opts, st.session_state["p_bench_app"]))
    st.session_state["p_bench_app"] = app_pick

    if app_pick == "Semua Pendekatan":
        f2.selectbox("Varian / Model", ["Semua Pendekatan (Terbaik per Skema)"], disabled=True)
        var_pick = "Semua Varian"
    else:
        df_sub_all = _get_approach_variant_df(app_pick)
        var_opts = ["Semua Varian"] + list(dict.fromkeys(df_sub_all["Varian"].tolist()))
        var_pick = f2.selectbox("Varian / Model", var_opts, index=safe_index(var_opts, st.session_state["p_bench_variant"]))
        st.session_state["p_bench_variant"] = var_pick

    metric_focus = f3.selectbox("Metrik Fokus", met_opts, index=safe_index(met_opts, st.session_state["p_bench_metric"]))
    st.session_state["p_bench_metric"] = metric_focus

    if app_pick == "Semua Pendekatan":
        df_view = df_bench.copy()
        df_view["Dataset"] = pd.Categorical(df_view["Dataset"], categories=["Original", "Flip", "Rotate"], ordered=True)
        render_section_head("Rekapitulasi 4 Pendekatan × 3 Dataset (n = 101)")
        st.dataframe(df_view.sort_values(metric_focus, ascending=False), width="stretch", hide_index=True)

        render_section_head("Perbandingan Lintas 3 Dataset")
        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                df_view.sort_values("Dataset"),
                x="Dataset",
                y=metric_focus,
                color="Pendekatan",
                barmode="group",
                text=df_view.sort_values("Dataset")[metric_focus].map(lambda v: f"{v:.3f}"),
                title=f"{metric_focus} per Skema Dataset",
                color_discrete_map=COLOR_MAP,
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(yaxis_range=[0, 1.0])
            st.plotly_chart(apply_chart_theme(fig_bar, height=370), width="stretch")

        with c2:
            df_line = df_view.sort_values("Dataset")
            fig_line = px.line(
                df_line,
                x="Dataset",
                y=metric_focus,
                color="Pendekatan",
                markers=True,
                title=f"Tren {metric_focus} Lintas Dataset",
                color_discrete_map=COLOR_MAP,
            )
            fig_line.update_traces(line={"width": 2.4}, marker={"size": 8})
            fig_line.update_layout(yaxis_range=[0.42, 0.88])
            st.plotly_chart(apply_chart_theme(fig_line, height=370), width="stretch")
    else:
        df_var = _get_approach_variant_df(app_pick)
        if var_pick != "Semua Varian":
            df_var = df_var[df_var["Varian"] == var_pick].copy()

        render_section_head(f"Performa Varian {app_pick} pada 3 Dataset (n = 101)")
        st.dataframe(df_var.sort_values(["Dataset", metric_focus], ascending=[True, False]), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                df_var.sort_values("Dataset"),
                x="Dataset",
                y=metric_focus,
                color="Varian",
                barmode="group",
                text=df_var.sort_values("Dataset")[metric_focus].map(lambda v: f"{v:.3f}"),
                title=f"{metric_focus} — {app_pick} (Original, Flip, Rotate)",
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(yaxis_range=[0, 1.0])
            st.plotly_chart(apply_chart_theme(fig_bar, height=370), width="stretch")

        with c2:
            fig_line = px.line(
                df_var.sort_values("Dataset"),
                x="Dataset",
                y=metric_focus,
                color="Varian",
                markers=True,
                title=f"Konsistensi Varian Lintas Dataset — {app_pick}",
            )
            fig_line.update_traces(line={"width": 2.4}, marker={"size": 8})
            fig_line.update_layout(yaxis_range=[0.42, 0.88])
            st.plotly_chart(apply_chart_theme(fig_line, height=370), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        best_rows = df_bench.sort_values("Accuracy", ascending=False).groupby("Pendekatan", as_index=False).first()
        categories = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Macro"]
        fig_radar = go.Figure()
        for _, br in best_rows.iterrows():
            app_name = br["Pendekatan"]
            ds_name = br["Dataset"]
            mean_spec = _radar_specificity(app_name, ds_name)
            if np.isnan(mean_spec):
                continue
            vals = [br["Accuracy"], br["Precision (macro)"], br["Recall (macro)"], mean_spec, br["F1 (macro)"]]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    opacity=0.5,
                    name=f"{app_name} ({ds_name})",
                    line={"color": COLOR_MAP.get(app_name, "#A1A1AA"), "width": 2},
                )
            )
        fig_radar.update_layout(
            polar={
                "bgcolor": "#121215",
                "radialaxis": {"visible": True, "range": [0.5, 0.95], "gridcolor": "rgba(255,255,255,0.08)"},
                "angularaxis": {"gridcolor": "rgba(255,255,255,0.08)"},
            },
            title="Profil Multi-Metrik Model Terbaik",
        )
        st.plotly_chart(apply_chart_theme(fig_radar, height=380), width="stretch")

    with c4:
        fig_scatter = px.scatter(
            df_bench,
            x="Waktu (s)",
            y="Accuracy",
            color="Pendekatan",
            symbol="Dataset",
            size="F1 (macro)",
            hover_data=["Model Terbaik", "Parameter", "F1 (macro)"],
            title="Waktu Pelatihan (detik) vs Akurasi Uji",
            color_discrete_map=COLOR_MAP,
        )
        fig_scatter.update_layout(yaxis_range=[0.45, 0.85])
        st.plotly_chart(apply_chart_theme(fig_scatter, height=380), width="stretch")

    render_section_head("Catatan Komparatif")
    cnn_orig = pick_benchmark(df_bench, "Deep Learning (CNN)", "Original")
    cnn_rot = pick_benchmark(df_bench, "Deep Learning (CNN)", "Rotate")
    tl_rot = pick_benchmark(df_bench, "Transfer Learning", "Rotate")
    tl_flip = pick_benchmark(df_bench, "Transfer Learning", "Flip")
    kl_orig = pick_benchmark(df_bench, "Klasik (SVM)", "Original")
    kl_rot = pick_benchmark(df_bench, "Klasik (SVM)", "Rotate")
    kl_flip = pick_benchmark(df_bench, "Klasik (SVM)", "Flip")
    kl_fastest_s = df_bench[df_bench["Pendekatan"] == "Klasik (SVM)"]["Waktu (s)"].min()
    lora_orig = pick_benchmark(df_bench, "LoRA", "Original")
    lora_flip = pick_benchmark(df_bench, "LoRA", "Flip")
    lora_rot = pick_benchmark(df_bench, "LoRA", "Rotate")
    st.markdown(
        '<div class="note-box">'
        f"<b>Deep Learning ({cnn_orig['Model Terbaik']})</b> meraih akurasi tertinggi "
        f"<b>{fmt_pct(cnn_orig['Accuracy'])}</b> (Original) dan <b>{fmt_pct(cnn_rot['Accuracy'])}</b> (Rotate) "
        "karena filter konvolusi langsung menyesuaikan diri pada tekstur serat bulu shuttlecock.<br>"
        f"<b>Transfer Learning</b> mencapai puncaknya pada <b>Rotate ({tl_rot['Model Terbaik']} — {fmt_pct(tl_rot['Accuracy'])})</b> "
        f"dan <b>Flip ({tl_flip['Model Terbaik']} — {fmt_pct(tl_flip['Accuracy'])})</b>, "
        "unggul di atas SVM tetapi sedikit di bawah CNN karena bobot backbone ImageNet dibekukan.<br>"
        f"<b>Klasik (SVM)</b> paling cepat dilatih (~{fmt_seconds(kl_fastest_s, 0)} detik) dengan akurasi "
        f"<b>{fmt_pct(kl_orig['Accuracy'])}</b> (Original) dan <b>{fmt_pct(kl_rot['Accuracy'])}</b> (Rotate), "
        f"namun turun drastis pada Flip (<b>{fmt_pct(kl_flip['Accuracy'])}</b>) karena orientasi gradien lokal HOG "
        "tidak invarian terhadap cermin penuh.<br>"
        f"<b>LoRA</b> (Low-Rank Adaptation, r=8, alpha=16) menempelkan adapter ringan pada bobot yang sudah ada: "
        f"<b>{lora_orig['Model Terbaik']}</b> menyamai puncak CNN di Original (<b>{fmt_pct(lora_orig['Accuracy'])}</b>), "
        f"<b>{lora_flip['Model Terbaik']}</b> unggul tipis di Flip (<b>{fmt_pct(lora_flip['Accuracy'])}</b>), "
        f"dan <b>{lora_rot['Model Terbaik']}</b> di Rotate (<b>{fmt_pct(lora_rot['Accuracy'])}</b>). "
        "Catatan: angka LoRA berasal dari dokumen eksperimen LoRA dengan basis pembanding TL dokumen "
        "(lihat halaman Evaluasi Detail › LoRA untuk provenance lengkap)."
        "</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Halaman 3: Evaluasi Detail
# ------------------------------------------------------------------------------

def render_page_detail():
    render_page_header(
        "Shuttlecock QC / Evaluasi Detail",
        "Evaluasi Detail per Pendekatan",
        "Rincian hyperparameter, confusion matrix, metrik per kelas, validasi silang 5-fold, "
        "proyeksi ruang fitur PCA 2D, kurva pelatihan per epoch, dan adapter LoRA (CNN+LoRA serta TL+LoRA).",
    )
    histories = load_json_if_exists(MODEL_DIR / "training_histories.json")
    ds_list = ["Original", "Flip", "Rotate"]
    tab_k, tab_dl, tab_tl, tab_lora = st.tabs(
        ["Klasik (SVM)", "Deep Learning (CNN)", "Transfer Learning", "LoRA"]
    )

    # --- TAB 1: KLASIK ---
    with tab_k:
        col_sel1, col_sel2 = st.columns([2, 1])
        ds_k = col_sel1.selectbox("Skema Dataset (Klasik)", ds_list, index=safe_index(ds_list, st.session_state["p_det_k_ds"]))
        norm_k = col_sel2.toggle("Normalisasi Confusion Matrix (%)", value=st.session_state["p_det_k_norm"])
        st.session_state["p_det_k_ds"] = ds_k
        st.session_state["p_det_k_norm"] = norm_k

        df_k = pd.DataFrame(KLASIK_TABLES[ds_k])
        st.dataframe(df_k, width="stretch", hide_index=True)

        cm_info = CONFUSION_MATRICES["Klasik (SVM)"][ds_k]
        df_cls_k = compute_per_class_metrics(cm_info["matrix"])

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                make_cm_heatmap(cm_info["matrix"], f"Confusion Matrix — {cm_info['model']} [{ds_k}]", normalize=norm_k),
                width="stretch",
            )
        with c2:
            df_cls_melt = df_cls_k.melt(id_vars="Kelas", value_vars=["Precision", "Recall", "Specificity", "F1-Score"], var_name="Metrik", value_name="Skor")
            fig_cls_k = px.bar(
                df_cls_melt, x="Kelas", y="Skor", color="Metrik", barmode="group",
                text=df_cls_melt["Skor"].map(lambda v: f"{v:.2f}"),
                title=f"Metrik per Kelas — {cm_info['model']} [{ds_k}]",
                color_discrete_sequence=["#E4E4E7", "#22C55E", "#71717A", "#F59E0B"],
            )
            fig_cls_k.update_traces(textposition="outside")
            fig_cls_k.update_layout(yaxis_range=[0, 1.08])
            st.plotly_chart(apply_chart_theme(fig_cls_k, height=370), width="stretch")

        st.dataframe(df_cls_k, width="stretch", hide_index=True)

        cv_info = KLASIK_CV_SCORES[ds_k]
        cv_col, pca_col = st.columns(2)
        with cv_col:
            cv_df = pd.DataFrame({"Fold": [f"Fold {i+1}" for i in range(5)], "Accuracy": cv_info["folds"]})
            fig_cv = px.bar(
                cv_df, x="Fold", y="Accuracy", text=cv_df["Accuracy"].map(lambda v: f"{v:.4f}"),
                title=f"5-Fold CV ({cv_info['model']} · Mean {cv_info['mean']:.4f} +/- {cv_info['std']:.4f})",
                color_discrete_sequence=["#71717A"],
            )
            fig_cv.add_hline(y=cv_info["mean"], line_dash="dash", line_color="#22C55E", annotation_text="Rata-rata")
            fig_cv.update_traces(textposition="outside")
            fig_cv.update_layout(yaxis_range=[0, 1.0])
            st.plotly_chart(apply_chart_theme(fig_cv, height=340), width="stretch")

        with pca_col:
            pca_path = MODEL_DIR / "pca_2d_coords.npz"
            if pca_path.exists():
                pca_npz = np.load(pca_path, allow_pickle=True)
                var_r = pca_npz["var_ratio"]
                pca_df = pd.DataFrame({
                    "PC1": pca_npz["pc1"],
                    "PC2": pca_npz["pc2"],
                    "Kelas": pca_npz["labels"],
                    "File": pca_npz["filenames"],
                })
                fig_pca = px.scatter(
                    pca_df, x="PC1", y="PC2", color="Kelas", hover_data=["File"],
                    color_discrete_map=COLOR_MAP,
                    title=f"Proyeksi Ruang Fitur PCA 2D ({var_r[0]*100:.1f}% + {var_r[1]*100:.1f}%)",
                )
                st.plotly_chart(apply_chart_theme(fig_pca, height=340), width="stretch")
            else:
                st.info("Proyeksi PCA 2D muncul otomatis setelah `pca_2d_coords.npz` tersedia.")

    # --- TAB 2: DEEP LEARNING (CNN) ---
    with tab_dl:
        col_d1, col_d2 = st.columns([2, 1])
        ds_dl = col_d1.selectbox("Skema Dataset (CNN)", ds_list, index=safe_index(ds_list, st.session_state["p_det_dl_ds"]))
        norm_dl = col_d2.toggle("Normalisasi Confusion Matrix (%)", value=st.session_state["p_det_dl_norm"], key="dl_norm_tog")
        st.session_state["p_det_dl_ds"] = ds_dl
        st.session_state["p_det_dl_norm"] = norm_dl

        df_dl = pd.DataFrame(DL_TABLES[ds_dl])
        st.dataframe(df_dl, width="stretch", hide_index=True)

        fig_cfg = px.bar(
            df_dl, x="Konfigurasi", y=["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"],
            barmode="group", title=f"Perbandingan 5 Konfigurasi CNN [{ds_dl}]",
            color_discrete_sequence=["#E4E4E7", "#22C55E", "#A1A1AA", "#F59E0B"],
        )
        fig_cfg.update_layout(yaxis_range=[0.55, 0.88])
        st.plotly_chart(apply_chart_theme(fig_cfg, height=350), width="stretch")

        cm_dl = CONFUSION_MATRICES["Deep Learning (CNN)"][ds_dl]
        df_cls_dl = compute_per_class_metrics(cm_dl["matrix"])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                make_cm_heatmap(cm_dl["matrix"], f"Confusion Matrix — {cm_dl['model']} [{ds_dl}]", normalize=norm_dl),
                width="stretch",
            )
        with c2:
            df_dl_m = df_cls_dl.melt(id_vars="Kelas", value_vars=["Precision", "Recall", "Specificity", "F1-Score"], var_name="Metrik", value_name="Skor")
            fig_cls_dl = px.bar(
                df_dl_m, x="Kelas", y="Skor", color="Metrik", barmode="group",
                text=df_dl_m["Skor"].map(lambda v: f"{v:.2f}"),
                title=f"Metrik per Kelas — {cm_dl['model']} [{ds_dl}]",
                color_discrete_sequence=["#E4E4E7", "#22C55E", "#71717A", "#F59E0B"],
            )
            fig_cls_dl.update_traces(textposition="outside")
            fig_cls_dl.update_layout(yaxis_range=[0, 1.08])
            st.plotly_chart(apply_chart_theme(fig_cls_dl, height=370), width="stretch")

        st.dataframe(df_cls_dl, width="stretch", hide_index=True)

        if histories and "cnn" in histories:
            render_section_head("Kurva Pelatihan CNN Config 4")
            make_learning_curve_fig(histories["cnn"], "Custom CNN Config 4")
        else:
            st.info("Kurva pelatihan otomatis tampil setelah `training_histories.json` tersedia.")

    # --- TAB 3: TRANSFER LEARNING ---
    with tab_tl:
        col_t1, col_t2 = st.columns([2, 1])
        ds_tl = col_t1.selectbox("Skema Dataset (Transfer Learning)", ds_list, index=safe_index(ds_list, st.session_state["p_det_tl_ds"]))
        norm_tl = col_t2.toggle("Normalisasi Confusion Matrix (%)", value=st.session_state["p_det_tl_norm"], key="tl_norm_tog")
        st.session_state["p_det_tl_ds"] = ds_tl
        st.session_state["p_det_tl_norm"] = norm_tl

        df_tl = pd.DataFrame(TL_TABLES[ds_tl])
        st.dataframe(df_tl, width="stretch", hide_index=True)

        all_tl_rows = []
        for d_name, rows in TL_TABLES.items():
            for r in rows:
                all_tl_rows.append({"Dataset": d_name, "Arsitektur": r["Arsitektur"], "Accuracy": r["Accuracy"], "F1 (macro)": r["F1 (macro)"]})
        fig_tl_all = px.bar(
            pd.DataFrame(all_tl_rows), x="Arsitektur", y="Accuracy", color="Dataset", barmode="group",
            text="Accuracy", title="Akurasi 3 Arsitektur Transfer Learning Lintas Dataset",
            color_discrete_sequence=["#A1A1AA", "#F59E0B", "#22C55E"],
        )
        fig_tl_all.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_tl_all.update_layout(yaxis_range=[0.55, 0.85])
        st.plotly_chart(apply_chart_theme(fig_tl_all, height=350), width="stretch")

        cm_tl = CONFUSION_MATRICES["Transfer Learning"][ds_tl]
        df_cls_tl = compute_per_class_metrics(cm_tl["matrix"])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                make_cm_heatmap(cm_tl["matrix"], f"Confusion Matrix — {cm_tl['model']} [{ds_tl}]", normalize=norm_tl),
                width="stretch",
            )
        with c2:
            df_tl_m = df_cls_tl.melt(id_vars="Kelas", value_vars=["Precision", "Recall", "Specificity", "F1-Score"], var_name="Metrik", value_name="Skor")
            fig_cls_tl = px.bar(
                df_tl_m, x="Kelas", y="Skor", color="Metrik", barmode="group",
                text=df_tl_m["Skor"].map(lambda v: f"{v:.2f}"),
                title=f"Metrik per Kelas — {cm_tl['model']} [{ds_tl}]",
                color_discrete_sequence=["#E4E4E7", "#22C55E", "#71717A", "#F59E0B"],
            )
            fig_cls_tl.update_traces(textposition="outside")
            fig_cls_tl.update_layout(yaxis_range=[0, 1.08])
            st.plotly_chart(apply_chart_theme(fig_cls_tl, height=370), width="stretch")

        st.dataframe(df_cls_tl, width="stretch", hide_index=True)

        if histories and "tl" in histories:
            render_section_head("Kurva Pelatihan ResNet50 (Rotate)")
            make_learning_curve_fig(histories["tl"], "ResNet50")
        else:
            st.info("Kurva pelatihan Transfer Learning otomatis tampil setelah `training_histories.json` tersedia.")

    # --- TAB 4: LoRA (CNN + LoRA & TL + LoRA) ---
    with tab_lora:
        col_l1, col_l2 = st.columns([1, 2.2])
        ds_lora = col_l1.selectbox(
            "Skema Dataset (LoRA)", ds_list, index=safe_index(ds_list, st.session_state["p_det_lora_ds"])
        )
        sub_lora = col_l2.radio(
            "Sub-Pendekatan LoRA",
            ["CNN + LoRA", "Transfer Learning + LoRA"],
            horizontal=True,
        )
        st.session_state["p_det_lora_ds"] = ds_lora
        st.caption(
            f"Konfigurasi adapter LoRA: r={LORA_CONFIG['rank']}, alpha={LORA_CONFIG['alpha']}, "
            f"optimizer {LORA_CONFIG['optimizer']}, learning rate {LORA_CONFIG['learning_rate']}, "
            f"batch size {LORA_CONFIG['batch_size']}, weight decay {LORA_CONFIG['weight_decay']}."
        )

        if sub_lora == "CNN + LoRA":
            cls_key = "CNN+LoRA"
            df_l = pd.DataFrame(LORA_CNN_TABLES[ds_lora])
            st.dataframe(df_l, width="stretch", hide_index=True)
            fig_lora = px.bar(
                df_l,
                x="Konfigurasi",
                y=["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"],
                barmode="group",
                title=f"CNN + LoRA — Metrik Makro [{ds_lora}]",
                color_discrete_sequence=["#E4E4E7", "#60A5FA", "#A1A1AA", "#F59E0B"],
            )
            fig_lora.update_layout(yaxis_range=[0.55, 0.85])
            st.plotly_chart(apply_chart_theme(fig_lora, height=340), width="stretch")
        else:
            cls_key = "TL+LoRA"
            df_l = pd.DataFrame(LORA_TL_TABLES[ds_lora])
            st.dataframe(df_l, width="stretch", hide_index=True)
            delta_rows = [
                {
                    "Arsitektur": arch,
                    "Akurasi TL Standard Dokumen (%)": round(LORA_TL_STANDARD_ACC[ds_lora][arch] * 100.0, 2),
                    "Selisih LoRA (poin %)": LORA_TL_DELTA[ds_lora][arch],
                }
                for arch in ("ResNet50", "VGG16", "MobileNetV2")
            ]
            df_delta = pd.DataFrame(delta_rows)
            fig_delta = px.bar(
                df_delta,
                x="Arsitektur",
                y="Selisih LoRA (poin %)",
                color="Arsitektur",
                text="Selisih LoRA (poin %)",
                title=f"Delta Akurasi TL + LoRA vs TL Standard Dokumen [{ds_lora}]",
                color_discrete_sequence=["#A1A1AA", "#60A5FA", "#71717A"],
            )
            fig_delta.update_traces(texttemplate="%{text:+.2f}", textposition="outside")
            fig_delta.add_hline(y=0, line_color="#3F3F46")
            fig_delta.update_layout(showlegend=False, yaxis_range=[-4, 6])
            st.plotly_chart(apply_chart_theme(fig_delta, height=330), width="stretch")
            st.dataframe(df_delta, width="stretch", hide_index=True)
            st.caption(
                "Detail metrik lengkap TL + LoRA hanya dilaporkan untuk VGG16. Delta dihitung terhadap "
                "akurasi TL standard pada dokumen eksperimen LoRA (VGG16 = 73,27% untuk semua dataset), "
                "bukan terhadap tabel Transfer Learning legacy dashboard."
            )

        st.caption(
            "Parameter adapter LoRA per arsitektur TL: "
            + "; ".join(
                f"{r['Arsitektur']} — {r['Layer LoRA']} layer, {r['Parameter LoRA']:,} parameter adapter, "
                f"{r['Parameter Dilatih']:,} dilatih ({r['Persentase dari Total']})".replace(",", ".")
                for r in LORA_ADAPTER_PARAMS
            )
        )

        pc = LORA_PER_CLASS.get(cls_key, {}).get(ds_lora)
        if pc:
            render_section_head(f"Metrik per Kelas — {pc['model']} [{ds_lora}]")
            df_pc = pd.DataFrame(pc["rows"])
            df_pc_m = df_pc.melt(
                id_vars="Kelas",
                value_vars=["Precision", "Recall", "Specificity", "F1-Score"],
                var_name="Metrik",
                value_name="Skor",
            )
            fig_pc = px.bar(
                df_pc_m, x="Kelas", y="Skor", color="Metrik", barmode="group",
                text=df_pc_m["Skor"].map(lambda v: f"{v:.2f}"),
                title=f"Metrik per Kelas — {pc['model']} [{ds_lora}]",
                color_discrete_sequence=["#E4E4E7", "#60A5FA", "#71717A", "#F59E0B"],
            )
            fig_pc.update_traces(textposition="outside")
            fig_pc.update_layout(yaxis_range=[0, 1.08])
            st.plotly_chart(apply_chart_theme(fig_pc, height=370), width="stretch")
            st.dataframe(df_pc, width="stretch", hide_index=True)
            st.caption(
                "Confusion matrix 3x3 lengkap LoRA tidak tersedia di dokumen eksperimen; tabel di atas "
                "direkonstruksi dari TP/FP/FN/TN per kelas yang dilaporkan."
            )
        else:
            st.info(
                "Metrik per kelas LoRA untuk kombinasi ini tidak dilaporkan di dokumen eksperimen; "
                "hanya ringkasan metrik makro pada tabel di atas yang tersedia."
            )

        st.markdown(
            '<div class="note-box">'
            f"<b>Provenance LoRA:</b> {html.escape(LORA_PROVENANCE['sumber'])}.<br>"
            f"<b>Protokol split:</b> {html.escape(LORA_PROVENANCE['protokol_split'])}<br>"
            f"<b>Status:</b> {LORA_PROVENANCE['status']} — artefak Live Testing LoRA: "
            "<code>tl_lora_best.keras</code> dan <code>cnn_lora_best.keras</code> + "
            "<code>cnn_lora_norm_stats.npz</code> (dilatih lewat notebook "
            "<code>Model/live_testing/Train_Live_Testing_Models_Colab.ipynb</code>).<br>"
            f"<b>Catatan:</b> {html.escape(LORA_PROVENANCE['catatan'])}"
            "</div>",
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# Halaman 4: Live Testing
# ------------------------------------------------------------------------------

def _entry_variant_ids(entry):
    """Kumpulkan variant_id dari preds sebuah entri cache (termasuk pemetaan nama model lama)."""
    out = set()
    for p in entry.get("preds", []):
        vid = p.get("variant_id") or LEGACY_MODEL_TO_VARIANT.get(p.get("model"))
        if vid:
            out.add(vid)
    return out


def render_prediction_result_view(entry, img_bgr, preds, img_hash, threshold):
    if not preds:
        st.error(
            "Model varian yang dipilih belum tersedia di folder saved_models. "
            "Klik Sinkronkan Model Drive atau jalankan notebook live testing terlebih dahulu."
        )
        return

    st.markdown(
        f'<div class="note-box"><span class="dot dot-green"></span>Tersimpan di cache: '
        f'<b>{html.escape(entry["filename"])}</b> · {html.escape(entry["source"])} · {html.escape(entry["timestamp"])}</div>',
        unsafe_allow_html=True,
    )

    prep = run_custom_preprocessing(img_bgr)
    render_section_head("Tahapan Preprocessing & Area Fokus Model")

    vis_cols = st.columns(5)
    vis_cols[0].image(prep["rgb"], caption="Asli", width="stretch")
    vis_cols[1].image(prep["gray_clahe"], caption="Grayscale + CLAHE", width="stretch")
    vis_cols[2].image(prep["sobel"], caption="Sobel", width="stretch")
    vis_cols[3].image(prep["canny"], caption="Canny", width="stretch")

    xai_cache = st.session_state["xai_cache"]
    xai_img, xai_caption = None, None
    for res in preds:
        vid = res.get("variant_id")
        if vid and (img_hash, vid) in xai_cache:
            xai_img, xai_caption = xai_cache[(img_hash, vid)]
            break
    if xai_img is None:
        for legacy_key in ("cnn", "tl"):
            if (img_hash, legacy_key) in xai_cache:
                xai_img, xai_caption = xai_cache[(img_hash, legacy_key)]
                break
    if xai_img is None:
        xai_img, xai_caption = prep["hog_vis"], "HOG (SVM)"
    vis_cols[4].image(xai_img, caption=xai_caption, width="stretch")

    render_section_head("Hasil Prediksi & Rekomendasi Quality Control")

    # Badge Akurasi Uji Terbaik & Keyakinan Tertinggi dihitung dari himpunan model yang dibandingkan.
    best_acc_ids = set()
    tested_specs = [get_live_variant(p.get("variant_id")) for p in preds]
    tested_specs = [s for s in tested_specs if s is not None]
    if tested_specs:
        max_acc = max(s["accuracy"] for s in tested_specs)
        best_acc_ids = {s["variant_id"] for s in tested_specs if s["accuracy"] == max_acc}

    max_conf = max(float(p["confidence"]) for p in preds)
    best_conf_ids = {p.get("variant_id") for p in preds if float(p["confidence"]) == max_conf}
    show_conf_badge = len(preds) > 1

    if len(preds) > 1:
        labels = [p["pred_label"] for p in preds]
        if len(set(labels)) == 1:
            st.markdown(
                f'<div class="note-box">Seluruh model ({len(preds)}) <b>sepakat</b> memprediksi '
                f'<b>{html.escape(labels[0])}</b>.</div>',
                unsafe_allow_html=True,
            )
        else:
            detail = " · ".join(
                f"{html.escape(p['model'])}: <b>{html.escape(p['pred_label'])}</b> ({p['confidence'] * 100:.1f}%)"
                for p in preds
            )
            st.markdown(
                f'<div class="note-box">Prediksi model berbeda: {detail}. Periksa fisik kok sebelum keputusan QC.</div>',
                unsafe_allow_html=True,
            )

    actual_label = entry.get("actual")
    cols_per_row = min(4, len(preds)) if len(preds) <= 4 else (3 if len(preds) in (5, 6) else 4)
    for row_start in range(0, len(preds), cols_per_row):
        row_preds = preds[row_start : row_start + cols_per_row]
        res_cols = st.columns(cols_per_row)
        for col_offset, res in enumerate(row_preds):
            idx_r = row_start + col_offset
            with res_cols[col_offset]:
                dot_c = "#22C55E" if res["pred_label"] == "Layak" else ("#EAB308" if res["pred_label"] == "Cukup Layak" else "#EF4444")
                match_txt = ""
                if actual_label:
                    tag = "Sesuai Aktual" if res["pred_label"] == actual_label else f"Aktual: {actual_label}"
                    match_txt = f" · {tag}"

                vid = res.get("variant_id")
                spec = get_live_variant(vid)
                badges_html = ""
                badge_items = []
                if vid and vid in best_acc_ids and len(preds) > 1:
                    badge_items.append(("res-badge-green", "Akurasi Uji Terbaik"))
                if show_conf_badge and vid and vid in best_conf_ids:
                    badge_items.append(("res-badge-amber", "Keyakinan Tertinggi"))
                if badge_items:
                    badges_html = '<div class="res-badges">' + "".join(
                        f'<span class="res-badge {cls}">{txt}</span>' for cls, txt in badge_items
                    ) + "</div>"

                acc_txt = f" · Benchmark {fmt_pct(spec['accuracy'])}" if spec else ""
                st.markdown(
                    f"""
                    <div class="res-card">
                        <div class="res-model">{html.escape(res['model'])}</div>
                        {badges_html}
                        <div class="res-label"><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{dot_c};margin-right:8px;vertical-align:middle;"></span>{html.escape(res['pred_label'])}</div>
                        <div class="res-meta">Confidence {res['confidence'] * 100:.2f}%{acc_txt}{html.escape(match_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                prob_df = pd.DataFrame({
                    "Kelas": list(res["probs"].keys()),
                    "Probabilitas": [v * 100 for v in res["probs"].values()],
                })
                fig_p = px.bar(
                    prob_df,
                    x="Probabilitas",
                    y="Kelas",
                    orientation="h",
                    color="Kelas",
                    color_discrete_map=COLOR_MAP,
                    text=prob_df["Probabilitas"].map(lambda v: f"{v:.1f}%"),
                )
                fig_p.update_traces(textposition="outside")
                fig_p.update_layout(xaxis_range=[0, 122], showlegend=False, title="", margin={"l": 12, "r": 32, "t": 10, "b": 22})
                st.plotly_chart(
                    apply_chart_theme(fig_p, height=185),
                    width="stretch",
                    key=f"prob_chart_{img_hash}_{vid or idx_r}",
                )

                qc = get_qc_recommendation(res["pred_label"], res["confidence"], threshold=threshold)
                if qc["level"] == "success":
                    st.success(f"{qc['status']} — {qc['tindakan']}")
                elif qc["level"] == "info":
                    st.info(f"{qc['status']} — {qc['tindakan']}")
                elif qc["level"] == "warning":
                    st.warning(f"{qc['status']} — {qc['tindakan']}")
                else:
                    st.error(f"{qc['status']} — {qc['tindakan']}")

    act1, act2 = st.columns([1.8, 3.2])
    act1.button(
        "Lanjut Beri Ulasan untuk Foto Ini",
        type="primary",
        width="stretch",
        on_click=go_to_review_for_entry,
        args=(entry["id"],),
    )
    act2.caption("Membuka langsung halaman Uji & Ulasan dengan foto ini terpilih dari cache.")


def render_page_live_testing():
    render_page_header(
        "Shuttlecock QC / Live Testing",
        "Pengujian Citra Langsung",
        "Uji citra shuttlecock lewat upload, kamera, atau sampel uji. Default menampilkan seluruh model aktif untuk perbandingan langsung.",
    )
    models_bundle = get_cached_models(str(MODEL_DIR))
    variant_status = scan_model_variants(str(MODEL_DIR))

    # Bar status ringkas 1 baris + tombol sinkronisasi sejajar di kanan
    bar_left, bar_right = st.columns([4.4, 1.15])
    with bar_left:
        short_names = {
            "Klasik (SVM)": "Klasik",
            "Deep Learning (CNN)": "CNN",
            "Transfer Learning": "TL",
            "LoRA": "LoRA",
        }
        parts = []
        for app_name in list(LIVE_TEST_CATALOG.keys()):
            variants = LIVE_TEST_CATALOG[app_name]
            n_ok = sum(1 for v in variants if variant_status.get(v["variant_id"]))
            dot_c = "green" if n_ok == len(variants) else "amber"
            label_s = short_names.get(app_name, app_name)
            parts.append(
                f'<span class="status-bar-item">'
                f'<span class="dot dot-{dot_c}"></span>{html.escape(label_s)}'
                f'<span class="status-bar-val">{n_ok}/{len(variants)}</span>'
                f"</span>"
            )
        st.markdown(f'<div class="status-bar">{"".join(parts)}</div>', unsafe_allow_html=True)
    with bar_right:
        if st.button("Sinkronkan Drive", width="stretch"):
            with st.spinner("Mengunduh model dari folder Google Drive..."):
                got = download_models_from_public_drive(MODEL_DIR, DRIVE_MODEL_FOLDER_ID)
            ensure_remote_models_ready.clear()
            get_cached_models.clear()
            if got:
                st.session_state["pending_toast"] = f"Berhasil memuat {len(got)} file model dari Drive."
                st.rerun()
            else:
                st.warning("Belum ada file model di folder Drive target.")

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.4, 1.0])
    approach = ctrl1.selectbox(
        "Pendekatan",
        LIVE_APPROACHES,
        index=safe_index(LIVE_APPROACHES, st.session_state["p_live_approach"]),
    )
    st.session_state["p_live_approach"] = approach

    if approach == "Semua Pendekatan":
        model_opts = ["Semua Model Aktif"] + LIVE_VARIANT_OPTIONS
    else:
        app_variants = LIVE_TEST_CATALOG.get(approach, [])
        model_opts = ["Semua Varian Pendekatan Ini"] + [v["full_label"] for v in app_variants]

    cur_model_lbl = (
        model_opts[0]
        if st.session_state["p_live_compare"] == "Semua Model"
        else LIVE_ID_TO_LABEL.get(st.session_state["p_live_single"], model_opts[0])
    )
    picked_model = ctrl2.selectbox(
        "Model",
        model_opts,
        index=safe_index(model_opts, cur_model_lbl),
        key=f"live_model_pick_{approach}",
    )
    threshold_pct = ctrl3.slider(
        "Ambang Keyakinan QC (%)", 40, 95, int(st.session_state["p_live_threshold"]), 5
    )
    st.session_state["p_live_threshold"] = threshold_pct
    threshold = threshold_pct / 100.0

    if picked_model in ("Semua Model Aktif", "Semua Varian Pendekatan Ini"):
        st.session_state["p_live_compare"] = "Semua Model"
        variant_ids = resolve_variant_ids(approach, "Semua Model", None)
    else:
        st.session_state["p_live_compare"] = "Satu Model"
        st.session_state["p_live_single"] = LIVE_LABEL_TO_ID[picked_model]
        variant_ids = resolve_variant_ids(approach, "Satu Model", st.session_state["p_live_single"])

    # Filter hanya ke varian yang aktif agar caption dan hasil akurat
    active_ids = [vid for vid in variant_ids if variant_status.get(vid)]
    if active_ids:
        variant_ids = active_ids
        st.caption(
            f"Menjalankan {len(variant_ids)} model aktif: "
            + " · ".join(LIVE_ID_TO_LABEL[v] for v in variant_ids)
        )
    else:
        st.warning("Belum ada artefak model aktif untuk pilihan ini. Klik Sinkronkan Model Drive atau latih lewat notebook Colab.")

    live_mode = st.radio(
        "Mode Input",
        LIVE_INPUT_MODES,
        index=safe_index(LIVE_INPUT_MODES, st.session_state["p_live_mode"]),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["p_live_mode"] = live_mode

    # --- MODE 1: UPLOAD TUNGGAL ---
    if live_mode == "Upload Tunggal":
        up = st.file_uploader(
            "Upload 1 foto shuttlecock (.jpg, .png, .heic, .heif)",
            type=["jpg", "jpeg", "png", "bmp", "webp", "heic", "heif"],
            key="live_single_uploader",
        )
        if up is not None:
            sig = (up.name, up.size)
            if sig != st.session_state["p_last_single_sig"]:
                img_bgr_new = read_bgr(up.getvalue())
                if img_bgr_new is None:
                    st.error("Gagal membaca file citra. Pastikan file tidak rusak.")
                else:
                    entry_new, _, _ = execute_and_cache_live_test(
                        img_bgr_new, up.name, "Upload Tunggal", models_bundle, variant_ids
                    )
                    st.session_state["p_last_single_sig"] = sig
                    if entry_new is not None:
                        st.session_state["pending_toast"] = f"Hasil prediksi {up.name} tersimpan ke cache."
                        st.rerun()
        else:
            st.session_state["p_last_single_sig"] = None

        cached_entry = get_history_entry_by_id(st.session_state["p_active_live_id"])
        if cached_entry is not None:
            img_bgr = read_bgr(cached_entry["img_path"])
            if img_bgr is not None:
                preds, img_hash = run_predictions_cached(img_bgr, models_bundle, variant_ids)
                if preds:
                    existing_ids = _entry_variant_ids(cached_entry)
                    if not set(variant_ids).issubset(existing_ids):
                        entry, updated_hist = save_live_cache_entry(
                            MODEL_DIR,
                            img_bgr,
                            cached_entry["filename"],
                            cached_entry["source"],
                            preds,
                            cached_entry.get("actual"),
                            existing_id=cached_entry["id"],
                        )
                        st.session_state["live_history"] = updated_hist
                    else:
                        entry = cached_entry
                    render_prediction_result_view(entry, img_bgr, preds, img_hash, threshold)
                else:
                    st.warning(
                        "Model varian yang dipilih belum tersedia. Pastikan artefak model di "
                        "saved_models sudah lengkap atau klik Sinkronkan Model Drive."
                    )
        else:
            st.markdown(
                '<div class="note-box">Upload 1 foto shuttlecock di atas untuk langsung melihat prediksi '
                "kedua model pembanding, preprocessing, area fokus model, dan rekomendasi quality control.</div>",
                unsafe_allow_html=True,
            )

    # --- MODE 2: UPLOAD BATCH ---
    elif live_mode == "Upload Batch":
        ups = st.file_uploader(
            "Upload beberapa foto shuttlecock sekaligus",
            type=["jpg", "jpeg", "png", "bmp", "webp", "heic", "heif"],
            accept_multiple_files=True,
            key="live_batch_uploader",
        )
        batch_model_lbl = st.selectbox(
            "Model untuk Uji Batch",
            LIVE_VARIANT_OPTIONS,
            index=safe_index(LIVE_VARIANT_OPTIONS, LIVE_ID_TO_LABEL.get(st.session_state["p_batch_variant"], LIVE_VARIANT_OPTIONS[0])),
        )
        batch_variant_id = LIVE_LABEL_TO_ID[batch_model_lbl]
        st.session_state["p_batch_variant"] = batch_variant_id

        if ups and st.button("Jalankan Prediksi Batch", type="primary"):
            rows_b = []
            prog = st.progress(0)
            for i, f_obj in enumerate(ups):
                img_b = read_bgr(f_obj.getvalue())
                if img_b is None:
                    rows_b.append({"File": f_obj.name, "Model": batch_model_lbl, "Prediksi": "Gagal Baca", "Keyakinan (%)": 0.0, "Status QC": "Error"})
                else:
                    entry, out_list, _ = execute_and_cache_live_test(
                        img_b, f_obj.name, "Upload Batch", models_bundle, [batch_variant_id]
                    )
                    if out_list:
                        r0 = out_list[0]
                        qc = get_qc_recommendation(r0["pred_label"], r0["confidence"], threshold=threshold)
                        rows_b.append({
                            "File": f_obj.name,
                            "Model": r0["model"],
                            "Prediksi": r0["pred_label"],
                            "Keyakinan (%)": round(r0["confidence"] * 100, 2),
                            "Status QC": qc["status"],
                        })
                prog.progress((i + 1) / len(ups))
            if rows_b:
                st.session_state["p_batch_df"] = pd.DataFrame(rows_b)
                st.session_state["pending_toast"] = f"Prediksi batch selesai ({len(rows_b)} citra tersimpan)."
                st.rerun()

        if st.session_state["p_batch_df"] is not None:
            df_b = st.session_state["p_batch_df"]
            render_section_head(f"Hasil Prediksi Batch ({len(df_b)} citra)")
            st.dataframe(df_b, width="stretch", hide_index=True)
            cb1, cb2 = st.columns(2)
            with cb1:
                cnt_pred = df_b["Prediksi"].value_counts().reset_index()
                cnt_pred.columns = ["Kelas", "Jumlah"]
                fig_bp = px.bar(cnt_pred, x="Kelas", y="Jumlah", color="Kelas", color_discrete_map=COLOR_MAP, text="Jumlah", title="Ringkasan Prediksi Batch")
                st.plotly_chart(apply_chart_theme(fig_bp, height=310), width="stretch")
            with cb2:
                cnt_qc = df_b["Status QC"].value_counts().reset_index()
                cnt_qc.columns = ["Status QC", "Jumlah"]
                fig_bq = px.pie(cnt_qc, names="Status QC", values="Jumlah", hole=0.5, title="Proporsi Keputusan QC")
                st.plotly_chart(apply_chart_theme(fig_bq, height=310), width="stretch")
            st.download_button(
                "Download Hasil Batch (CSV)",
                data=df_b.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_batch_shuttlecock.csv",
                mime="text/csv",
            )

    # --- MODE 3: KAMERA ---
    elif live_mode == "Kamera":
        cam_file = st.camera_input("Ambil foto shuttlecock dari kamera")
        if cam_file is not None:
            cam_sig = (cam_file.name, cam_file.size)
            if cam_sig != st.session_state["p_last_cam_sig"]:
                img_cam = read_bgr(cam_file.getvalue())
                if img_cam is not None:
                    ts_name = f"kamera_{datetime.now().strftime('%H%M%S')}.jpg"
                    entry_cam, _, _ = execute_and_cache_live_test(
                        img_cam, ts_name, "Kamera", models_bundle, variant_ids
                    )
                    st.session_state["p_last_cam_sig"] = cam_sig
                    if entry_cam is not None:
                        st.session_state["pending_toast"] = f"Foto kamera ({ts_name}) tersimpan ke cache."
                        st.rerun()
            cached_cam = get_history_entry_by_id(st.session_state["p_active_live_id"])
            if cached_cam is not None:
                img_c = read_bgr(cached_cam["img_path"])
                if img_c is not None:
                    preds_c, hash_c = run_predictions_cached(img_c, models_bundle, variant_ids)
                    if preds_c:
                        render_prediction_result_view(cached_cam, img_c, preds_c, hash_c, threshold)
        else:
            st.session_state["p_last_cam_sig"] = None

    # --- MODE 4: SAMPEL DATA UJI ---
    else:
        df_test = get_test_split_df(str(DATA_DIR))
        if df_test.empty:
            st.info("Data uji lokal belum tersedia. Sinkronkan dataset di halaman Ringkasan & Dataset.")
        else:
            df_test["display_name"] = df_test.apply(lambda r: f"{r['filename']} (Aktual: {r['target']})", axis=1)
            options_t = df_test["display_name"].tolist()
            safe_idx = min(int(st.session_state["p_sample_idx"]), len(options_t) - 1)
            c_sm1, c_sm2 = st.columns([3, 1.2])
            picked = c_sm1.selectbox("Pilih Sampel dari 101 Data Uji", options_t, index=safe_idx)
            st.session_state["p_sample_idx"] = options_t.index(picked)
            row_t = df_test.iloc[st.session_state["p_sample_idx"]]

            with c_sm2:
                st.write("")
                st.write("")
                run_sample_btn = st.button("Uji & Simpan Sampel Ini", type="primary", width="stretch")

            img_t = read_bgr(row_t["path"])
            if img_t is not None:
                if run_sample_btn:
                    entry, preds, img_hash = execute_and_cache_live_test(
                        img_t, row_t["filename"], "Sampel Data Uji", models_bundle, variant_ids, actual_label=row_t["target"]
                    )
                    if entry is not None:
                        st.session_state["pending_toast"] = f"Sampel {row_t['filename']} tersimpan ke cache."
                        st.rerun()
                else:
                    img_h_preview = compute_image_hash(img_t)
                    existing_same = next((it for it in st.session_state["live_history"] if it["id"] == img_h_preview), None)
                    if existing_same is not None:
                        preds, img_hash = run_predictions_cached(img_t, models_bundle, variant_ids)
                        render_prediction_result_view(existing_same, img_t, preds, img_hash, threshold)
                    else:
                        col_pv1, col_pv2 = st.columns([1, 2])
                        col_pv1.image(cv2.resize(cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB), (260, 260)), caption=picked, width="stretch")
                        col_pv2.markdown(
                            '<div class="note-box">Klik <b>Uji & Simpan Sampel Ini</b> untuk menjalankan prediksi dan '
                            "menyimpan sampel ke cache tanpa menimpa foto upload sebelumnya secara tidak sengaja.</div>",
                            unsafe_allow_html=True,
                        )

    # --- PANEL RIWAYAT CACHE ---
    hist = st.session_state.get("live_history", [])
    if hist:
        render_section_head(f"Riwayat Cache Pengujian ({len(hist)} foto)")
        hist_df = pd.DataFrame([
            {
                "Waktu": it["timestamp"],
                "File": it["filename"],
                "Sumber": it["source"],
                "Model": it["primary_model"],
                "Prediksi": it["primary_pred"],
                "Keyakinan (%)": round(it["primary_conf"] * 100, 1),
            }
            for it in hist
        ])
        st.dataframe(hist_df, width="stretch", hide_index=True)

        hc1, hc2, hc3 = st.columns([2.6, 1.2, 1.2])
        hist_labels = [f"{it['filename']} ({it['source']} · {it['primary_pred']} {it['primary_conf']*100:.0f}%)" for it in hist]
        active_idx = next((i for i, it in enumerate(hist) if it["id"] == st.session_state["p_active_live_id"]), 0)
        picked_h = hc1.selectbox("Buka Foto dari Cache", hist_labels, index=active_idx)
        chosen_entry = hist[hist_labels.index(picked_h)]

        with hc2:
            st.write("")
            st.write("")
            st.button(
                "Buka Foto Ini",
                width="stretch",
                on_click=select_cached_live_entry,
                args=(chosen_entry["id"],),
            )
        with hc3:
            st.write("")
            st.write("")
            if st.button("Bersihkan Cache", width="stretch"):
                clear_live_cache_history(MODEL_DIR)
                st.session_state["live_history"] = []
                st.session_state["p_active_live_id"] = None
                st.session_state["p_rev_live_id"] = None
                st.session_state["pred_cache"] = {}
                st.session_state["xai_cache"] = {}
                st.rerun()


# ------------------------------------------------------------------------------
# Halaman 5: Uji & Ulasan
# ------------------------------------------------------------------------------

def render_page_review_audit():
    render_page_header(
        "Shuttlecock QC / Uji & Ulasan",
        "Uji & Ulasan Prediksi (Audit Penguji)",
        "Verifikasi langsung hasil prediksi model dengan catatan kondisi fisik kok. "
        "Pilihan sumber citra dan log ulasan tersimpan otomatis.",
    )

    models_bundle = get_cached_models(str(MODEL_DIR))
    df_test = get_test_split_df(str(DATA_DIR))
    hist = st.session_state.get("live_history", [])

    src_mode = st.radio(
        "Sumber Citra",
        REVIEW_SOURCES,
        index=safe_index(REVIEW_SOURCES, st.session_state["p_rev_src"]),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["p_rev_src"] = src_mode

    img_bgr = None
    img_name = ""
    actual_lbl = None
    precomputed_preds = None

    if src_mode == "Hasil Live Testing":
        if not hist:
            st.markdown(
                '<div class="note-box">Belum ada foto di cache Live Testing. '
                "Uji minimal satu foto di halaman <b>Live Testing</b> terlebih dahulu.</div>",
                unsafe_allow_html=True,
            )
        else:
            hist_labels = [
                f"{it['filename']} — {it['source']} ({it['primary_pred']}, {it['primary_conf']*100:.1f}%) [{it['timestamp']}]"
                for it in hist
            ]
            sel_idx = next((i for i, it in enumerate(hist) if it["id"] == st.session_state["p_rev_live_id"]), 0)
            chosen_lbl = st.selectbox("Pilih Foto dari Cache Live Testing", hist_labels, index=sel_idx)
            chosen_item = hist[hist_labels.index(chosen_lbl)]
            st.session_state["p_rev_live_id"] = chosen_item["id"]

            img_bgr = read_bgr(chosen_item["img_path"])
            img_name = chosen_item["filename"]
            actual_lbl = chosen_item.get("actual")
            precomputed_preds = chosen_item.get("preds", [])

    elif src_mode == "Sampel Data Uji":
        if df_test.empty:
            st.info("Data uji lokal belum tersedia. Sinkronkan dataset atau gunakan mode Upload Baru.")
        else:
            r1, r2, r3 = st.columns([1.2, 2.3, 1.3])
            if r1.button("Sampel Acak", width="stretch"):
                st.session_state["p_audit_idx"] = int(np.random.randint(0, len(df_test)))
            blind_mode = r3.checkbox("Mode Blind Test", value=bool(st.session_state["p_blind_mode"]))
            st.session_state["p_blind_mode"] = blind_mode
            idx_cur = r2.slider("Indeks Sampel Uji (0 - 100)", 0, len(df_test) - 1, int(st.session_state["p_audit_idx"]))
            st.session_state["p_audit_idx"] = idx_cur
            row_a = df_test.iloc[idx_cur]
            img_bgr = read_bgr(row_a["path"])
            img_name = row_a["filename"]
            actual_lbl = None if blind_mode else row_a["target"]

    else:
        up_rev = st.file_uploader(
            "Upload citra shuttlecock untuk diuji & diulas",
            type=["jpg", "jpeg", "png", "heic", "heif"],
            key="rev_direct_upload",
        )
        if up_rev is not None:
            rev_sig = (up_rev.name, up_rev.size)
            if rev_sig != st.session_state["p_last_rev_up_sig"]:
                raw_up = read_bgr(up_rev.getvalue())
                if raw_up is not None:
                    entry_u, _, _ = execute_and_cache_live_test(
                        raw_up, up_rev.name, "Upload Ulasan", models_bundle, [st.session_state["p_rev_variant"]]
                    )
                    st.session_state["p_last_rev_up_sig"] = rev_sig
                    if entry_u is not None:
                        st.session_state["p_rev_upload_id"] = entry_u["id"]
                        st.session_state["pending_toast"] = f"Citra {up_rev.name} tersimpan ke cache."
                        st.rerun()
        else:
            st.session_state["p_last_rev_up_sig"] = None

        if st.session_state["p_rev_upload_id"]:
            item_up = get_history_entry_by_id(st.session_state["p_rev_upload_id"])
            if item_up is not None:
                img_bgr = read_bgr(item_up["img_path"])
                img_name = item_up["filename"]
                precomputed_preds = item_up.get("preds", [])

    if img_bgr is not None:
        model_rev = st.selectbox(
            "Model yang Diulas",
            LIVE_VARIANT_OPTIONS,
            index=safe_index(
                LIVE_VARIANT_OPTIONS,
                LIVE_ID_TO_LABEL.get(st.session_state["p_rev_variant"], LIVE_VARIANT_OPTIONS[0]),
            ),
        )
        rev_variant_id = LIVE_LABEL_TO_ID[model_rev]
        st.session_state["p_rev_variant"] = rev_variant_id

        active_pred = None
        if precomputed_preds:
            for pp in precomputed_preds:
                pp_vid = pp.get("variant_id") or LEGACY_MODEL_TO_VARIANT.get(pp.get("model"))
                if pp_vid == rev_variant_id:
                    active_pred = pp
                    break
        if active_pred is None:
            preds_now, _ = run_predictions_cached(img_bgr, models_bundle, [rev_variant_id])
            active_pred = preds_now[0] if preds_now else None

        col_img, col_form = st.columns([1, 1.35])
        with col_img:
            rgb_show = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (320, 320))
            st.image(rgb_show, caption=f"{img_name}", width="stretch")
            if active_pred:
                dot_c = "#22C55E" if active_pred["pred_label"] == "Layak" else ("#EAB308" if active_pred["pred_label"] == "Cukup Layak" else "#EF4444")
                act_txt = f" · Aktual: {actual_lbl}" if actual_lbl else ""
                st.markdown(
                    f"""
                    <div class="res-card">
                        <div class="res-model">{html.escape(active_pred['model'])}</div>
                        <div class="res-label"><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{dot_c};margin-right:8px;vertical-align:middle;"></span>{html.escape(active_pred['pred_label'])}</div>
                        <div class="res-meta">Confidence {active_pred['confidence'] * 100:.1f}%{html.escape(act_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Model belum dimuat; ulasan manual tetap dapat disimpan.")

        with col_form:
            with st.form("form_uji_ulasan", clear_on_submit=True):
                st.markdown("**Input Ulasan Penguji**")
                pred_default = active_pred["pred_label"] if active_pred else "Layak"
                conf_default = round(active_pred["confidence"] * 100, 2) if active_pred else 0.0
                model_label = active_pred["model"] if active_pred else model_rev

                kesesuaian = st.radio("Kesesuaian Prediksi Model", ["Sesuai", "Kurang Tepat"], horizontal=True)
                verif_label = st.selectbox(
                    "Label Menurut Penguji",
                    CLASS_ORDER,
                    index=safe_index(CLASS_ORDER, pred_default),
                )
                tags = st.multiselect(
                    "Kondisi Fisik yang Terlihat",
                    [
                        "Bulu Utuh & Simetris",
                        "Bulu Renggang / Sedikit Bengkok",
                        "Tulang Bulu Patah / Rontok",
                        "Kepala Gabus Rusak / Penyok",
                        "Sudut Foto Atas/Bawah Kurang Jelas",
                        "Pantulan Cahaya / Background Mengganggu",
                    ],
                )
                catatan = st.text_area(
                    "Catatan Pengamatan",
                    placeholder="Contoh: Dua helai bulu bagian samping retak tipis sehingga lebih tepat masuk Tidak Layak.",
                )
                submitted = st.form_submit_button("Simpan Hasil Uji & Ulasan", type="primary")
                if submitted:
                    saved_ok = save_review_record({
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "File": img_name,
                        "Model": model_label,
                        "Prediksi Model": pred_default,
                        "Keyakinan (%)": conf_default,
                        "Verifikasi Penguji": verif_label,
                        "Status Kesesuaian": kesesuaian,
                        "Tag Kondisi": "; ".join(tags) if tags else "-",
                        "Catatan Ulasan": catatan.strip() if catatan.strip() else "-",
                    })
                    msg = f"Ulasan untuk {img_name} tersimpan ke review_log.csv." if saved_ok else f"Ulasan untuk {img_name} tersimpan di sesi aktif."
                    st.session_state["pending_toast"] = msg
                    st.rerun()

    render_section_head("Statistik & Rekapitulasi Uji Ulasan")
    records = load_review_log()
    if not records:
        st.markdown(
            '<div class="note-box">Belum ada ulasan tersimpan. Uji satu foto di atas lalu klik '
            "<b>Simpan Hasil Uji & Ulasan</b> untuk melihat statistik dan confusion matrix lapangan.</div>",
            unsafe_allow_html=True,
        )
        return

    df_rev = pd.DataFrame(records)
    total_rev = len(df_rev)
    sesuai_cnt = int((df_rev["Status Kesesuaian"] == "Sesuai").sum())
    koreksi_cnt = total_rev - sesuai_cnt
    match_rate = (sesuai_cnt / total_rev * 100.0) if total_rev > 0 else 0.0
    avg_conf = float(df_rev["Keyakinan (%)"].mean()) if total_rev > 0 else 0.0

    render_stat_strip([
        {"label": "Total Diulas", "value": f"{total_rev}", "note": "Tersimpan di review_log.csv"},
        {"label": "Tingkat Kesesuaian", "value": f"{match_rate:.1f}%", "note": f"{sesuai_cnt} prediksi sesuai", "dot": "green"},
        {"label": "Dikoreksi Penguji", "value": f"{koreksi_cnt}", "note": "Perlu tinjauan lanjut", "dot": "amber" if koreksi_cnt > 0 else "green"},
        {"label": "Rata-rata Confidence", "value": f"{avg_conf:.1f}%", "note": "Skor model pada sampel"},
    ])

    st.write("")
    v1, v2 = st.columns(2)
    with v1:
        grp_cls = df_rev.groupby(["Verifikasi Penguji", "Status Kesesuaian"]).size().reset_index(name="Jumlah")
        fig_r1 = px.bar(
            grp_cls, x="Verifikasi Penguji", y="Jumlah", color="Status Kesesuaian", barmode="group",
            text="Jumlah", title="Kesesuaian Prediksi per Kelas Verifikasi",
            color_discrete_map={"Sesuai": "#22C55E", "Kurang Tepat": "#EF4444"},
        )
        fig_r1.update_traces(textposition="outside")
        st.plotly_chart(apply_chart_theme(fig_r1, height=340), width="stretch")

    with v2:
        cm_field = np.zeros((3, 3), dtype=int)
        for _, rr in df_rev.iterrows():
            if rr["Verifikasi Penguji"] in CM_LABELS and rr["Prediksi Model"] in CM_LABELS:
                cm_field[CM_LABELS.index(rr["Verifikasi Penguji"]), CM_LABELS.index(rr["Prediksi Model"])] += 1
        st.plotly_chart(
            make_cm_heatmap(cm_field.tolist(), "Confusion Matrix Lapangan (Penguji vs Prediksi)"),
            width="stretch",
        )

    all_tags = []
    for t_str in df_rev["Tag Kondisi"]:
        if isinstance(t_str, str) and t_str != "-":
            all_tags.extend([x.strip() for x in t_str.split(";") if x.strip()])
    if all_tags:
        tag_df = pd.Series(all_tags).value_counts().reset_index()
        tag_df.columns = ["Kondisi Fisik", "Frekuensi"]
        fig_tags = px.bar(
            tag_df, x="Frekuensi", y="Kondisi Fisik", orientation="h", text="Frekuensi",
            title="Catatan Kondisi Fisik Terbanyak",
            color_discrete_sequence=["#71717A"],
        )
        fig_tags.update_traces(textposition="outside")
        st.plotly_chart(apply_chart_theme(fig_tags, height=290), width="stretch")

    st.dataframe(df_rev, width="stretch", hide_index=True)

    dl1, dl2 = st.columns([2, 1])
    dl1.download_button(
        "Download Log Ulasan (CSV)",
        data=df_rev.to_csv(index=False).encode("utf-8"),
        file_name="log_uji_ulasan_shuttlecock.csv",
        mime="text/csv",
    )
    if dl2.button("Hapus Log Ulasan"):
        st.session_state["review_records"] = []
        if REVIEW_LOG_PATH.exists():
            REVIEW_LOG_PATH.unlink()
        st.rerun()


# ------------------------------------------------------------------------------
# Halaman 6: Analisis & QC
# ------------------------------------------------------------------------------

def render_page_error_business():
    render_page_header(
        "Shuttlecock QC / Analisis & QC",
        "Analisis Kesalahan & Simulasi Ambang Keyakinan",
        "Pola misklasifikasi terbesar antar kelas, trade-off otomatisasi sortir terhadap akurasi, "
        "dan rekomendasi implementasi quality control.",
    )

    app_opts = list(APPROACH_ORDER)
    ds_opts = ["Original", "Flip", "Rotate"]

    c_sel1, c_sel2 = st.columns(2)
    app_err = c_sel1.selectbox("Pendekatan", app_opts, index=safe_index(app_opts, st.session_state["p_err_app"]))
    ds_err = c_sel2.selectbox("Skema Dataset", ds_opts, index=safe_index(ds_opts, st.session_state["p_err_ds"]))
    st.session_state["p_err_app"] = app_err
    st.session_state["p_err_ds"] = ds_err

    if app_err == "LoRA":
        pc_info = None
        for sub in ("TL+LoRA", "CNN+LoRA"):
            pc_info = LORA_PER_CLASS.get(sub, {}).get(ds_err)
            if pc_info:
                pc_info = (sub, pc_info)
                break
        if pc_info is None:
            st.info(
                "Analisis kesalahan & Confusion Matrix 3x3 pendekatan LoRA tidak tersedia di dokumen "
                "eksperimen untuk skema ini. Pilih pendekatan lain atau lihat metrik per kelas LoRA "
                "di halaman Evaluasi Detail › LoRA."
            )
            return
        sub_name, info = pc_info
        df_pc_err = pd.DataFrame(info["rows"])
        df_pc_err["Pasangan Kesalahan"] = df_pc_err.apply(
            lambda r: "Salah klasifikasi (FN/FP per kelas)", axis=1
        )
        st.markdown(
            f'<div class="note-box"><b>LoRA ({sub_name} — {info["model"]} [{ds_err}])</b>: '
            "Confusion matrix lengkap tidak dilaporkan di dokumen eksperimen; tabel di bawah memuat "
            "TP/FP/FN/TN per kelas sebagai dasar analisis kesalahan.</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(df_pc_err, width="stretch", hide_index=True)
        fig_lora_err = px.bar(
            df_pc_err.melt(id_vars="Kelas", value_vars=["TP", "FP", "FN", "TN"], var_name="Komponen", value_name="Jumlah"),
            x="Kelas", y="Jumlah", color="Komponen", barmode="group", text="Jumlah",
            title=f"Komponen Confusion Matrix per Kelas — {info['model']} [{ds_err}]",
            color_discrete_sequence=["#22C55E", "#EF4444", "#EAB308", "#A1A1AA"],
        )
        fig_lora_err.update_traces(textposition="outside")
        st.plotly_chart(apply_chart_theme(fig_lora_err, height=340), width="stretch")
        render_section_head("Simulasi Ambang Keyakinan (Otomatisasi vs Cek Manual)")
        st.caption("Simulasi ambang keyakinan hanya tersedia untuk 3 model legacy (test_predictions_cache.json).")
        return

    cm_info = CONFUSION_MATRICES[app_err][ds_err]
    err_df = compute_error_pairs(cm_info["matrix"])

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.plotly_chart(
            make_cm_heatmap(cm_info["matrix"], f"Confusion Matrix — {cm_info['model']} [{ds_err}]", normalize=False),
            width="stretch",
        )
    with col_e2:
        fig_err = px.bar(
            err_df,
            x="Jumlah",
            y="Pasangan Kesalahan",
            orientation="h",
            color="Tingkat Risiko",
            text="Jumlah",
            title=f"Pola Misklasifikasi — {cm_info['model']} [{ds_err}]",
            color_discrete_map={"Tinggi (Selisih 2 Tingkat)": "#EF4444", "Sedang (Kelas Berdekatan)": "#A1A1AA"},
        )
        fig_err.update_traces(textposition="outside")
        st.plotly_chart(apply_chart_theme(fig_err, height=370), width="stretch")

    st.dataframe(err_df, width="stretch", hide_index=True)

    render_section_head("Simulasi Ambang Keyakinan (Otomatisasi vs Cek Manual)")
    cache_data = load_json_if_exists(MODEL_DIR / "test_predictions_cache.json")
    if cache_data:
        df_cache = pd.DataFrame(cache_data)
        sim_opts = ["Deep Learning (CNN)", "Transfer Learning (ResNet50)", "Klasik (SVM)"]
        sim_model = st.selectbox("Model Simulasi", sim_opts, index=safe_index(sim_opts, st.session_state["p_sim_model"]))
        st.session_state["p_sim_model"] = sim_model
        prefix = "cnn" if "CNN" in sim_model else ("tl" if "ResNet50" in sim_model else "svm")

        thresholds = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
        sim_rows = []
        for th in thresholds:
            auto_sub = df_cache[df_cache[f"{prefix}_conf"] >= th]
            cov = len(auto_sub) / len(df_cache) * 100.0
            auto_acc = (auto_sub[f"{prefix}_pred"] == auto_sub["actual"]).mean() * 100.0 if len(auto_sub) > 0 else 0.0
            sim_rows.append({
                "Ambang Keyakinan (%)": int(th * 100),
                "Diproses Otomatis (%)": round(cov, 1),
                "Akurasi Bagian Otomatis (%)": round(auto_acc, 1),
                "Perlu Cek Manual (%)": round(100.0 - cov, 1),
            })
        df_sim = pd.DataFrame(sim_rows)

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(x=df_sim["Ambang Keyakinan (%)"], y=df_sim["Akurasi Bagian Otomatis (%)"], mode="lines+markers", name="Akurasi Otomatis (%)", line={"color": "#22C55E", "width": 2.6}))
        fig_sim.add_trace(go.Scatter(x=df_sim["Ambang Keyakinan (%)"], y=df_sim["Diproses Otomatis (%)"], mode="lines+markers", name="Cakupan Otomatis (%)", line={"color": "#E4E4E7", "width": 2.4}))
        fig_sim.add_trace(go.Scatter(x=df_sim["Ambang Keyakinan (%)"], y=df_sim["Perlu Cek Manual (%)"], mode="lines+markers", name="Perlu Cek Manual (%)", line={"color": "#71717A", "dash": "dash", "width": 2}))
        fig_sim.update_layout(
            title=f"Trade-off Ambang Keyakinan pada 101 Data Uji ({sim_model})",
            xaxis_title="Ambang Keyakinan (%)",
            yaxis_title="Persentase (%)",
            yaxis_range=[0, 108],
        )
        st.plotly_chart(apply_chart_theme(fig_sim, height=370), width="stretch")
        st.dataframe(df_sim, width="stretch", hide_index=True)
    else:
        st.info("Kurva simulasi ambang keyakinan aktif otomatis setelah `test_predictions_cache.json` tersedia.")

    render_section_head("Rekomendasi Implementasi Quality Control")
    p_min, p_max, s_min, s_max = layak_metric_range()
    st.markdown(
        '<div class="note-box">'
        f"<b>1. Kelas Layak Paling Konsisten:</b> Precision {fmt_pct(p_min)}–{fmt_pct(p_max)} dan "
        f"Specificity {fmt_pct(s_min)}–{fmt_pct(s_max)} (rentang sembilan model pada halaman ini) karena "
        "simetri lingkaran bulu utuh sangat distinktif.<br>"
        "<b>2. Area Borderline Utama:</b> Kesalahan terbanyak berada di perbatasan <i>Cukup Layak</i> dan "
        "<i>Tidak Layak</i> pada retakan halus tulang bulu.<br>"
        "<b>3. Sudut Pengambilan Citra:</b> Dataset belum mencatat sudut kamera, sehingga klaim keunggulan "
        "sudut tertentu belum dapat diverifikasi dari data ini dan perlu eksperimen terpisah.<br>"
        "<b>4. Human-in-the-Loop:</b> Titik kerja awal di kisaran <b>65%–70%</b> mengikuti kurva simulasi di atas "
        "— citra di atas ambang dipilah otomatis, kasus borderline dialihkan ke verifikasi cepat petugas."
        "</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Sidebar & Routing Utama
# ------------------------------------------------------------------------------

def main():
    init_persistent_state()

    if st.session_state.get("pending_toast"):
        st.toast(st.session_state["pending_toast"])
        st.session_state["pending_toast"] = None

    dfs_side = get_cached_dataset(str(DATA_DIR))
    mods_side = get_cached_models(str(MODEL_DIR))
    n_orig = len(dfs_side.get("Original", pd.DataFrame()))
    n_models = len(mods_side.get("variants", {}))
    n_variants = len(LIVE_TEST_VARIANTS)
    n_cache = len(st.session_state.get("live_history", []))
    n_reviews = len(load_review_log())

    d_dot = "green" if n_orig >= 501 else "amber"
    m_dot = "green" if n_models == n_variants else "amber"

    top_l, top_r = st.columns([0.07, 0.93])
    with top_l:
        with st.popover("≡", help="Menu Navigasi & Status"):
            st.markdown(
                """
                <div class="sb-brand">
                    <div class="sb-title">Shuttlecock QC</div>
                    <div class="sb-meta">ML 7D · 501 citra · 4 pendekatan</div>
                </div>
                <div class="sb-section-label">Menu</div>
                """,
                unsafe_allow_html=True,
            )
            page = st.radio(
                "Navigasi",
                NAV_PAGES,
                key="nav_radio",
                label_visibility="collapsed",
            )
            st.markdown(
                f"""
                <div class="sb-footer">
                    <div class="sb-section-label">Status</div>
                    <div class="sb-stat"><span><span class="dot dot-{d_dot}"></span>Dataset</span><span class="sb-stat-val">{n_orig}</span></div>
                    <div class="sb-stat"><span><span class="dot dot-{m_dot}"></span>Model</span><span class="sb-stat-val">{n_models}/{n_variants}</span></div>
                    <div class="sb-stat"><span><span class="dot dot-zinc"></span>Cache Uji</span><span class="sb-stat-val">{n_cache}</span></div>
                    <div class="sb-stat"><span><span class="dot dot-zinc"></span>Ulasan</span><span class="sb-stat-val">{n_reviews}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.link_button("Folder Model Drive", DRIVE_MODEL_FOLDER_URL, width="stretch")

    with top_r:
        st.markdown(
            f'<div class="top-crumb">Shuttlecock QC / {html.escape(page)}</div>',
            unsafe_allow_html=True,
        )

    if page == NAV_PAGES[0]:
        render_page_overview()
    elif page == NAV_PAGES[1]:
        render_page_benchmark()
    elif page == NAV_PAGES[2]:
        render_page_detail()
    elif page == NAV_PAGES[3]:
        render_page_live_testing()
    elif page == NAV_PAGES[4]:
        render_page_review_audit()
    else:
        render_page_error_business()


if __name__ == "__main__":
    main()
