"""Halaman 1: Ringkasan proyek, sinkronisasi Google Drive, EDA, dan simulasi preprocessing."""

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from metrics_data import CLASS_ORDER, DRIVE_DATASET_URLS, EDA_SUMMARY, get_benchmark_df
from src.state import (
    DATA_DIR,
    compute_brightness_contrast_sample,
    fmt_pct,
    get_cached_dataset,
    get_test_split_df,
    safe_index,
)
from src.styles import COLOR_MAP, apply_chart_theme, render_page_header, render_section_head, render_stat_strip
from utils_inference import read_bgr, run_custom_preprocessing, sync_dataset_from_drive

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
        g1, g2 = st.columns([1, 2], vertical_alignment="bottom")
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


