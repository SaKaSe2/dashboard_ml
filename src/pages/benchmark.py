"""Halaman 2: Perbandingan performa antar 4 pendekatan dan varian lintas 3 skema dataset."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from metrics_data import (
    APPROACH_ORDER,
    CONFUSION_MATRICES,
    DL_TABLES,
    KLASIK_TABLES,
    LORA_CNN_TABLES,
    LORA_PER_CLASS,
    LORA_TL_TABLES,
    TL_TABLES,
    compute_per_class_metrics,
    get_benchmark_df,
)
from src.state import fmt_pct, fmt_seconds, pick_benchmark, safe_index
from src.styles import COLOR_MAP, apply_chart_theme, render_page_header, render_section_head, render_stat_strip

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


