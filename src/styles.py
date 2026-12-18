"""Tema visual Monochrome Carbon, komponen header/strip metrik, dan tema grafik Plotly."""

import html
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from metrics_data import CM_LABELS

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
    padding-top: 2.3rem;
    padding-bottom: 3.5rem;
    max-width: 1260px;
}

/* Top header bar menyatu tanpa memotong konten */
header[data-testid="stHeader"] {
    background-color: rgba(9, 9, 11, 0.9) !important;
    backdrop-filter: blur(8px);
}

/* Sembunyikan sidebar permanen karena navigasi memakai Top Navigation Bar */
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="collapsedControl"] {
    display: none !important;
}

/* Top status pill di ujung kanan Top Nav Bar */
.top-status {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.85rem;
    height: 38px;
    font-size: 0.78rem;
    color: var(--fg-muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.top-status a {
    color: var(--fg);
    text-decoration: none;
    border: 1px solid var(--border-strong);
    background-color: var(--surface-2);
    border-radius: 6px;
    padding: 0.25rem 0.6rem;
    font-weight: 500;
    font-size: 0.76rem;
}
.top-status a:hover {
    background-color: #27272A;
    border-color: #52525B;
}
.top-divider {
    border-bottom: 1px solid var(--border);
    margin: 0.45rem 0 1.05rem 0;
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

/* Bar status ringkas 1 baris untuk Live Testing (tinggi & garis atas-bawah persis sama dengan tombol) */
div[data-testid="stMarkdownContainer"]:has(.status-bar) {
    margin: 0 !important;
    padding: 0 !important;
}
div[data-testid="stElementContainer"]:has(.status-bar),
div[data-testid="stElementContainer"]:has(.stButton) {
    margin-bottom: 0 !important;
}
.status-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.15rem;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    height: 38px;
    min-height: 38px;
    box-sizing: border-box;
    padding: 0 0.95rem;
    margin: 0;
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

/* Kontainer kartu hasil prediksi menyatu (1 kotak untuk label + grafik) */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.res-head) {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 0.85rem 0.95rem 0.55rem 0.95rem !important;
}
.res-head {
    min-height: 96px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    margin-bottom: 0.15rem;
}
.res-model {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--fg-subtle);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.res-label {
    font-size: 1.2rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--fg);
    margin: 0.22rem 0 0.18rem 0;
}
.res-meta {
    font-size: 0.76rem;
    font-variant-numeric: tabular-nums;
    color: var(--fg-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.res-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.28rem;
    margin-top: 0.28rem;
}
/* Kartu ringkas untuk halaman Uji & Ulasan */
.res-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-top: 0.55rem;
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

/* Segmented radio horizontal tanpa lingkaran radio */
div[data-testid="stRadio"] div[role="radiogroup"] {
    display: inline-flex !important;
    flex-direction: row !important;
    flex-wrap: wrap;
    align-items: center;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 0.2rem 0.25rem;
    gap: 0.15rem;
}
div[data-testid="stRadio"] div[role="radiogroup"] label {
    border-radius: 5px;
    padding: 0.3rem 0.62rem !important;
    margin: 0 !important;
    white-space: nowrap;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background-color: #27272A !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label p {
    font-size: 0.82rem !important;
    color: var(--fg-muted) !important;
    white-space: nowrap !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--fg) !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child,
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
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

div[data-testid="stCheckbox"] {
    min-height: 38px;
    display: flex;
    align-items: center;
    margin: 0 !important;
}

.stButton > button,
.stDownloadButton > button,
.stLinkButton > a,
div[data-testid="stFormSubmitButton"] > button {
    border-radius: 7px !important;
    min-height: 38px !important;
    height: 38px !important;
    box-sizing: border-box !important;
    margin: 0 !important;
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


def render_section_head(text):
    st.markdown(f'<div class="sec-head">{html.escape(text)}</div>', unsafe_allow_html=True)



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
