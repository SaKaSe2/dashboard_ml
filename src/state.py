"""Konstanta navigasi/katalog, state persisten lintas halaman, cache model/dataset, dan log ulasan."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from metrics_data import (
    APPROACH_ORDER,
    CLASS_ORDER,
    CM_LABELS,
    CONFUSION_MATRICES,
    DRIVE_MODEL_FOLDER_ID,
    LIVE_TEST_CATALOG,
    LIVE_TEST_VARIANTS,
    get_live_variant,
)
from utils_inference import (
    compute_gradcam_overlay,
    compute_image_hash,
    compute_tl_activation_map,
    download_models_from_public_drive,
    load_live_cache_history,
    load_saved_models,
    load_variant_bundle,
    predict_variant,
    save_live_cache_entry,
    scan_local_dataset,
    scan_model_variants,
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
    """Unduh otomatis artefak model dari Drive publik saat berjalan di server cloud."""
    in_cloud = os.environ.get("SHUTTLECOCK_AUTO_SYNC_MODELS") == "1" or Path("/mount/src").exists()
    if not in_cloud:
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


@st.cache_resource(max_entries=2, show_spinner=False)
def get_cached_variant_bundle(model_dir_str, variant_id):
    """Muat satu varian model secara lazy dengan batas cache agar hemat RAM di cloud."""
    ensure_remote_models_ready(model_dir_str)
    return load_variant_bundle(model_dir_str, variant_id)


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
    bundles = models_bundle.get("variants", {}) if isinstance(models_bundle, dict) else {}

    outputs = []
    for vid in variant_ids:
        ckey = (img_hash, vid)
        if ckey not in pred_cache:
            bundle = bundles.get(vid) or get_cached_variant_bundle(str(MODEL_DIR), vid)
            if bundle is None:
                continue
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

