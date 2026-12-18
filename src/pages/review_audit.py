"""Halaman 5: Verifikasi & ulasan prediksi penguji (human-in-the-loop audit) serta statistik lapangan."""

import html
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from metrics_data import CLASS_ORDER, CM_LABELS
from src.state import (
    DATA_DIR,
    LEGACY_MODEL_TO_VARIANT,
    LIVE_ID_TO_LABEL,
    LIVE_LABEL_TO_ID,
    LIVE_VARIANT_OPTIONS,
    MODEL_DIR,
    REVIEW_LOG_PATH,
    REVIEW_SOURCES,
    ensure_remote_models_ready,
    execute_and_cache_live_test,
    get_history_entry_by_id,
    get_test_split_df,
    load_review_log,
    run_predictions_cached,
    safe_index,
    save_review_record,
)
from src.styles import apply_chart_theme, make_cm_heatmap, render_page_header, render_section_head, render_stat_strip
from utils_inference import read_bgr

def render_page_review_audit():
    render_page_header(
        "Shuttlecock QC / Uji & Ulasan",
        "Uji & Ulasan Prediksi (Audit Penguji)",
        "Verifikasi langsung hasil prediksi model dengan catatan kondisi fisik kok. "
        "Pilihan sumber citra dan log ulasan tersimpan otomatis.",
    )

    ensure_remote_models_ready(str(MODEL_DIR))
    models_bundle = None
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
            r1, r2, r3 = st.columns([1.2, 2.3, 1.3], vertical_alignment="bottom")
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


