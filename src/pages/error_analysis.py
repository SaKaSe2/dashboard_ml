"""Halaman 6: Analisis kesalahan misklasifikasi, simulasi ambang keyakinan, dan rekomendasi QC."""

import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from metrics_data import (
    APPROACH_ORDER,
    CONFUSION_MATRICES,
    LORA_PER_CLASS,
    compute_error_pairs,
)
from src.state import MODEL_DIR, fmt_pct, layak_metric_range, load_json_if_exists, safe_index
from src.styles import apply_chart_theme, make_cm_heatmap, render_page_header, render_section_head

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
