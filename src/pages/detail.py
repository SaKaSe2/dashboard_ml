"""Halaman 3: Evaluasi detail per pendekatan (Klasik, CNN, Transfer Learning, dan LoRA)."""

import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from metrics_data import (
    CONFUSION_MATRICES,
    DL_TABLES,
    KLASIK_CV_SCORES,
    KLASIK_TABLES,
    LORA_ADAPTER_PARAMS,
    LORA_CNN_TABLES,
    LORA_CONFIG,
    LORA_PER_CLASS,
    LORA_PROVENANCE,
    LORA_TL_DELTA,
    LORA_TL_STANDARD_ACC,
    LORA_TL_TABLES,
    TL_TABLES,
    compute_per_class_metrics,
)
from src.state import MODEL_DIR, load_json_if_exists, safe_index
from src.styles import (
    COLOR_MAP,
    apply_chart_theme,
    make_cm_heatmap,
    make_learning_curve_fig,
    render_page_header,
    render_section_head,
)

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
        col_sel1, col_sel2 = st.columns([2, 1], vertical_alignment="bottom")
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
        col_d1, col_d2 = st.columns([2, 1], vertical_alignment="bottom")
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
        col_t1, col_t2 = st.columns([2, 1], vertical_alignment="bottom")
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
        col_l1, col_l2 = st.columns([1, 2.2], vertical_alignment="bottom")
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


