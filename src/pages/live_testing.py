"""Halaman 4: Pengujian citra langsung (Upload Tunggal, Batch, Kamera, Sampel Uji) dan disk cache."""

import html
from datetime import datetime

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from metrics_data import DRIVE_MODEL_FOLDER_ID, LIVE_TEST_CATALOG, get_live_variant
from src.state import (
    DATA_DIR,
    LEGACY_MODEL_TO_VARIANT,
    LIVE_APPROACHES,
    LIVE_ID_TO_LABEL,
    LIVE_INPUT_MODES,
    LIVE_LABEL_TO_ID,
    LIVE_VARIANT_OPTIONS,
    MODEL_DIR,
    ensure_remote_models_ready,
    execute_and_cache_live_test,
    fmt_pct,
    get_cached_models,
    get_history_entry_by_id,
    get_test_split_df,
    go_to_review_for_entry,
    resolve_variant_ids,
    run_predictions_cached,
    safe_index,
    select_cached_live_entry,
)
from src.styles import COLOR_MAP, apply_chart_theme, render_page_header, render_section_head
from utils_inference import (
    clear_live_cache_history,
    compute_image_hash,
    download_models_from_public_drive,
    get_qc_recommendation,
    read_bgr,
    run_custom_preprocessing,
    save_live_cache_entry,
    scan_model_variants,
)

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

    # Bar status ringkas 1 baris + tombol sinkronisasi sejajar persis
    bar_left, bar_right = st.columns([4.4, 1.15], vertical_alignment="center")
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

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.4, 1.0], vertical_alignment="bottom")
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
                        col_pv1, _ = st.columns([1, 2])
                        col_pv1.image(cv2.resize(cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB), (260, 260)), caption=picked, width="stretch")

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


