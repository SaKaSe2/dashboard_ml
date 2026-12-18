"""Modul utilitas dataset Google Drive, preprocessing citra, quick-train, Grad-CAM, dan inferensi."""

import io
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

from metrics_data import (
    CLASS_ORDER,
    CM_LABELS,
    DATASET_CLASSES,
    DRIVE_DATASET_IDS,
    DRIVE_MODEL_FOLDER_ID,
    IMG_SIZE_CNN,
    IMG_SIZE_KLASIK,
    IMG_SIZE_TL,
    LABEL_MAP,
    LIVE_TEST_CATALOG,
    LIVE_TEST_VARIANTS,
    MODEL_ARTIFACT_FILES,
    SEED,
    VAL_RATIO,
    VALID_EXT,
    get_live_variant,
)


# ------------------------------------------------------------------------------
# 1. Utilitas Google Drive (Anti-Limit 50 File & Sync Folder Model Permanen)
# ------------------------------------------------------------------------------

def extract_folder_id(url_or_id):
    """Ambil Folder ID dari URL Google Drive atau kembalikan langsung jika sudah berupa ID."""
    text = str(url_or_id).strip()
    match = re.search(r"/folders/([a-zA-Z0-9_-]+)", text)
    if match:
        return match.group(1)
    match_id = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", text)
    if match_id:
        return match_id.group(1)
    return text


def list_public_drive_folder(folder_id, timeout=20):
    """Pindai daftar file/subfolder pada folder Google Drive publik lewat embeddedfolderview."""
    fid = extract_folder_id(folder_id)
    url = f"https://drive.google.com/embeddedfolderview?id={fid}#list"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", "ignore")
    return re.findall(
        r'id="entry-([^"]+)"[^>]*>.*?<div class="flip-entry-title">([^<]+)</div>',
        html,
        re.S,
    )


def _download_single_drive_file(fid, dest_path, retries=2, min_bytes=1024):
    """Unduh satu file publik Google Drive dengan validasi agar tidak menyimpan halaman HTML limit."""
    dest_path = Path(dest_path)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        return True

    url = f"https://drive.google.com/uc?export=download&id={fid}"
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                ctype = resp.headers.get("Content-Type", "").lower()
                data = resp.read()
                head_l = data[:128].lstrip().lower()
                is_html = (
                    ("text/html" in ctype)
                    or head_l.startswith(b"<!doctype html")
                    or head_l.startswith(b"<html")
                )
                if (not is_html) and len(data) >= min_bytes:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_bytes(data)
                    return True
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))

    # Fallback lewat gdown jika file berukuran besar membutuhkan token konfirmasi
    try:
        import gdown
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        out = gdown.download(id=fid, output=str(dest_path), quiet=True)
        if out and dest_path.exists() and dest_path.stat().st_size >= min_bytes:
            head_l = dest_path.read_bytes()[:128].lstrip().lower()
            if not (head_l.startswith(b"<!doctype html") or head_l.startswith(b"<html")):
                return True
            dest_path.unlink(missing_ok=True)
    except Exception:
        pass
    return False


def sync_dataset_from_drive(
    data_root,
    folder_ids=None,
    versions=None,
    max_workers=8,
    enable_local_fallback=True,
    progress_callback=None,
):
    """Sinkronkan dataset dari 3 folder Google Drive publik (Original, Flip, Rotate)."""
    root = Path(data_root)
    if folder_ids is None:
        folder_ids = DRIVE_DATASET_IDS
    if versions is None:
        versions = ["Original", "Flip", "Rotate"]

    report = {}
    for ver in versions:
        ver_fid = extract_folder_id(folder_ids[ver])
        ver_dir = root / ver
        ver_dir.mkdir(parents=True, exist_ok=True)
        report[ver] = {}

        try:
            subfolders = dict((title.strip(), eid) for eid, title in list_public_drive_folder(ver_fid))
        except Exception as exc:
            report[ver]["error"] = str(exc)
            continue

        for cls_name in DATASET_CLASSES:
            cls_dir = ver_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            sub_fid = subfolders.get(cls_name)
            if not sub_fid:
                report[ver][cls_name] = {"downloaded": 0, "existing": 0, "failed": 0, "total": 0}
                continue

            entries = list_public_drive_folder(sub_fid)
            valid_entries = [
                (eid, fname.strip())
                for eid, fname in entries
                if Path(fname.strip()).suffix.lower() in VALID_EXT
            ]

            to_download = []
            existing = 0
            for eid, fname in valid_entries:
                dst = cls_dir / fname
                if dst.exists() and dst.stat().st_size > 1024:
                    existing += 1
                else:
                    to_download.append((eid, dst))

            downloaded = 0
            failed = 0
            if to_download:
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    results = list(ex.map(lambda args: _download_single_drive_file(args[0], args[1]), to_download))
                downloaded = sum(1 for ok in results if ok)
                failed = len(results) - downloaded

            total_ready = len([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXT])
            report[ver][cls_name] = {
                "existing": existing,
                "downloaded": downloaded,
                "failed": failed,
                "total": total_ready,
            }
            if progress_callback:
                progress_callback(f"[{ver} / {cls_name}] Siap: {total_ready} citra (baru: {downloaded}, gagal: {failed})")

    # Proteksi fallback lokal jika sebagian citra Flip/Rotate terblokir rate-limit Google Drive
    if enable_local_fallback and (root / "Original").exists():
        rng = np.random.default_rng(SEED)
        for cls_name in DATASET_CLASSES:
            orig_dir = root / "Original" / cls_name
            if not orig_dir.exists():
                continue
            orig_files = sorted(
                [p for p in orig_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXT],
                key=lambda x: x.stem.lower(),
            )
            for p in orig_files:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                angle = float(sign * rng.uniform(10.0, 15.0))
                for ver_aug in ["Flip", "Rotate"]:
                    if ver_aug not in versions:
                        continue
                    aug_dir = root / ver_aug / cls_name
                    aug_dir.mkdir(parents=True, exist_ok=True)
                    existing_match = list(aug_dir.glob(f"{p.stem}.*"))
                    if existing_match and existing_match[0].stat().st_size > 1024:
                        continue
                    img_bgr = read_bgr(p)
                    if img_bgr is None:
                        continue
                    dst = aug_dir / f"{p.stem}.jpg"
                    if ver_aug == "Flip":
                        cv2.imwrite(str(dst), cv2.flip(img_bgr, 1), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    else:
                        h, w = img_bgr.shape[:2]
                        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
                        rot_img = cv2.warpAffine(
                            img_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                        )
                        cv2.imwrite(str(dst), rot_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            for ver_aug in ["Flip", "Rotate"]:
                if ver_aug in report and cls_name in report[ver_aug]:
                    aug_dir = root / ver_aug / cls_name
                    report[ver_aug][cls_name]["total"] = len(
                        [f for f in aug_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXT]
                    )

    return report


def scan_local_dataset(data_root):
    """Pindai dataset lokal menjadi kamus DataFrame per versi (Original, Flip, Rotate)."""
    root = Path(data_root)
    dfs = {}
    for ver in ["Original", "Flip", "Rotate"]:
        ver_dir = root / ver
        rows = []
        if ver_dir.exists():
            for cls_name in DATASET_CLASSES:
                cls_dir = ver_dir / cls_name
                if not cls_dir.exists():
                    continue
                files = sorted(
                    [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXT],
                    key=lambda x: x.stem.lower(),
                )
                for p in files:
                    rows.append({
                        "kelas_dataset": cls_name,
                        "target": LABEL_MAP[cls_name],
                        "filename": p.name,
                        "stem": p.stem,
                        "ext": p.suffix.lower(),
                        "path": str(p),
                    })
        dfs[ver] = pd.DataFrame(rows)
    return dfs


def download_models_from_public_drive(model_dir, folder_id=DRIVE_MODEL_FOLDER_ID):
    """Unduh artefak model yang sudah tersimpan di folder Drive publik tanpa perlu login."""
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    fid = extract_folder_id(folder_id)
    downloaded = []
    try:
        entries = list_public_drive_folder(fid)
    except Exception:
        return downloaded

    entry_map = {title.strip(): eid for eid, title in entries}
    pending = []
    for fname in MODEL_ARTIFACT_FILES:
        if fname not in entry_map:
            continue
        dst = target_dir / fname
        if dst.exists() and dst.stat().st_size >= 64:
            downloaded.append(fname)
        else:
            pending.append((fname, entry_map[fname], dst))

    if pending:
        # Gunakan min_bytes=64 agar file kecil seperti cnn_norm_stats.npz (~540 B) tetap lolos validasi
        def _fetch(item):
            fname, eid, dst = item
            ok = _download_single_drive_file(eid, dst, retries=2, min_bytes=64)
            return fname if ok else None

        with ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(_fetch, pending):
                if res is not None:
                    downloaded.append(res)
    return downloaded


def upload_models_to_drive_colab(model_dir, folder_id=DRIVE_MODEL_FOLDER_ID):
    """Upload seluruh artefak model ke folder Google Drive (membutuhkan 1x auth Colab)."""
    from google.colab import auth
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    auth.authenticate_user()
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    service = build("drive", "v3", credentials=creds)

    fid = extract_folder_id(folder_id)
    target_dir = Path(model_dir)

    # Cari file eksisting di folder target agar nama yang sama di-update (tidak duplikat)
    query = f"'{fid}' in parents and trashed = false"
    existing_resp = service.files().list(
        q=query,
        fields="files(id, name)",
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()
    existing_map = {f["name"]: f["id"] for f in existing_resp.get("files", [])}

    uploaded = []
    for fname in MODEL_ARTIFACT_FILES:
        fpath = target_dir / fname
        if not fpath.exists():
            continue
        media = MediaFileUpload(str(fpath), resumable=True)
        if fname in existing_map:
            service.files().update(
                fileId=existing_map[fname],
                media_body=media,
                supportsAllDrives=True,
            ).execute()
        else:
            meta = {"name": fname, "parents": [fid]}
            service.files().create(
                body=meta,
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            ).execute()
        uploaded.append(fname)
    return uploaded


# ------------------------------------------------------------------------------
# 2. Pembacaan Citra & Pipeline Preprocessing (Identik dengan Notebook Tim)
# ------------------------------------------------------------------------------

def read_bgr(path_or_bytes):
    """Baca JPG/PNG/HEIC dari path atau bytes, koreksi rotasi EXIF, kembalikan BGR."""
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            im = Image.open(io.BytesIO(path_or_bytes))
        else:
            im = Image.open(path_or_bytes)
        im = ImageOps.exif_transpose(im).convert("RGB")
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def preprocess_gray_clahe(img_bgr, size=IMG_SIZE_KLASIK, clahe_clip=2.0, blur_ksize=3):
    """Konversi grayscale, resize, Gaussian blur, dan peningkatan kontras lokal CLAHE."""
    k = int(blur_ksize)
    if k % 2 == 0:
        k += 1
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    if k >= 3:
        g = cv2.GaussianBlur(g, (k, k), 0)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    return clahe.apply(g)


def sobel_mag(g):
    """Hitung magnitudo tepi Sobel (3x3) dinormalisasi ke 0-255."""
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny_edge(g, low_ratio=0.66, high_ratio=1.33):
    """Deteksi tepi Canny adaptif berbasis nilai median intensitas piksel."""
    v = np.median(g)
    low = int(max(0, low_ratio * v))
    high = int(min(255, high_ratio * v))
    return cv2.Canny(g, low, high)


def run_custom_preprocessing(img_bgr, clahe_clip=2.0, blur_ksize=3, low_ratio=0.66, high_ratio=1.33):
    """Kembalikan seluruh tahap preprocessing + visualisasi HOG + histogram 16-bin untuk EDA."""
    rgb_resized = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (IMG_SIZE_KLASIK, IMG_SIZE_KLASIK))
    g = preprocess_gray_clahe(img_bgr, size=IMG_SIZE_KLASIK, clahe_clip=clahe_clip, blur_ksize=blur_ksize)
    sobel = sobel_mag(g)
    canny = canny_edge(g, low_ratio=low_ratio, high_ratio=high_ratio)
    _, hog_vis = hog(
        sobel,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True,
    )
    hog_vis_norm = cv2.normalize(hog_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hist = cv2.calcHist([g], [0], None, [16], [0, 256]).flatten()
    hist_norm = hist / (hist.sum() + 1e-6)
    return {
        "rgb": rgb_resized,
        "gray_clahe": g,
        "sobel": sobel,
        "canny": canny,
        "hog_vis": hog_vis_norm,
        "hist_16": hist_norm,
    }


def extract_classical_features(img_bgr, mode="canny"):
    """Ekstraksi 1.783 fitur klasik (HOG 1764 + 3 edge stats + 16 grayscale histogram)."""
    g = preprocess_gray_clahe(img_bgr, size=IMG_SIZE_KLASIK)
    edge = sobel_mag(g) if mode.lower() == "sobel" else canny_edge(g)
    h = hog(edge, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    density = (edge > 0).mean() if mode.lower() == "canny" else (edge > edge.mean()).mean()
    stats = [float(edge.mean()), float(edge.std()), float(density)]
    hist = cv2.calcHist([g], [0], None, [16], [0, 256]).flatten()
    hist_norm = hist / (hist.sum() + 1e-6)
    return np.concatenate([h, stats, hist_norm]).astype(np.float32)


def preprocess_cnn_tensor(img_bgr, size=IMG_SIZE_CNN):
    """Bangun tensor 3-channel (64x64x3) [Gray+CLAHE, Sobel, Canny] untuk Custom CNN."""
    g = preprocess_gray_clahe(img_bgr, size=size)
    s = sobel_mag(g)
    c = canny_edge(g)
    return np.stack([g, s, c], axis=-1).astype(np.float32) / 255.0


def preprocess_tl_tensor(img_bgr, size=IMG_SIZE_TL):
    """Bangun tensor 3-channel (128x128x3) [LAB L+CLAHE, Sobel, Canny] skala 0-255 untuk Transfer Learning."""
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    s = sobel_mag(l_clahe)
    c = canny_edge(l_clahe)
    return np.stack([l_clahe, s, c], axis=-1).astype(np.float32)


# ------------------------------------------------------------------------------
# 3. Quick-Train 3 Model Terbaik + Simpan Artefak untuk Dashboard
# ------------------------------------------------------------------------------

def train_and_save_best_models(data_root, model_dir, progress_callback=None):
    """Latih 3 model terbaik (SVM Canny OvR, Custom CNN Config 4, ResNet50 Rotate) dan simpan artefaknya."""
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models, optimizers, regularizers
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input as prep_resnet

    def log(msg):
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dfs = scan_local_dataset(data_root)
    df_orig = dfs["Original"]
    df_rot = dfs["Rotate"]

    if len(df_orig) < 50:
        raise RuntimeError(f"Dataset Original tidak lengkap ({len(df_orig)} citra). Jalankan sinkronisasi dulu.")

    le = LabelEncoder().fit(CLASS_ORDER)
    y_all = le.transform(df_orig["target"])
    idx_all = np.arange(len(df_orig))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, stratify=y_all, random_state=SEED)
    y_tr, y_te = y_all[idx_tr], y_all[idx_te]

    # Validation set internal dipisahkan dari data uji: EarlyStopping & ReduceLROnPlateau hanya
    # melihat subset ini, sedangkan 101 data uji dipakai sekali untuk evaluasi akhir.
    idx_fit, idx_val = train_test_split(
        idx_tr, test_size=VAL_RATIO, stratify=y_all[idx_tr], random_state=SEED
    )
    y_fit, y_val = y_all[idx_fit], y_all[idx_val]
    log(f"      Split internal: {len(idx_fit)} train / {len(idx_val)} validation / {len(idx_te)} test")

    # --- A. Model 1: Klasik (Canny + SVM OvR, C=10, gamma='scale', PCA 95%) ---
    log("[1/3] Mengekstraksi fitur klasik (Canny + HOG) dan melatih SVM terbaik...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        X_canny = np.array(
            list(ex.map(lambda p: extract_classical_features(read_bgr(p), mode="canny"), df_orig["path"])),
            dtype=np.float32,
        )

    base_svm = SVC(C=10, gamma="scale", kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=SEED)),
        ("svm", OneVsRestClassifier(base_svm)),
    ])
    svm_pipe.fit(X_canny[idx_tr], y_tr)
    svm_probs = svm_pipe.predict_proba(X_canny[idx_te])
    svm_preds = np.argmax(svm_probs, axis=1)
    log(f"      SVM selesai | Test Acc = {accuracy_score(y_te, svm_preds):.4f}")
    joblib.dump({"pipeline": svm_pipe, "classes": list(le.classes_), "filter": "canny"}, out_dir / "svm_best.joblib")

    # Simpan proyeksi PCA 2D seluruh dataset Original untuk visualisasi ruang fitur di Halaman 3
    scaler_2d = StandardScaler()
    X_scaled_all = scaler_2d.fit_transform(X_canny)
    pca_2d = PCA(n_components=2, random_state=SEED)
    coords_2d = pca_2d.fit_transform(X_scaled_all)
    np.savez(
        out_dir / "pca_2d_coords.npz",
        pc1=coords_2d[:, 0],
        pc2=coords_2d[:, 1],
        labels=df_orig["target"].values,
        filenames=df_orig["filename"].values,
        var_ratio=pca_2d.explained_variance_ratio_,
    )

    # --- B. Model 2: Deep Learning (Custom CNN Config 4 - Original) ---
    log("[2/3] Melatih Deep Learning Custom CNN Config 4 (SGD Nesterov, BS 32)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        X_cnn_all = np.array(
            list(ex.map(lambda p: preprocess_cnn_tensor(read_bgr(p), size=IMG_SIZE_CNN), df_orig["path"])),
            dtype=np.float32,
        )
    X_fit_cnn_raw = X_cnn_all[idx_fit]
    X_val_cnn_raw = X_cnn_all[idx_val]
    X_te_cnn_raw = X_cnn_all[idx_te]
    # Statistik normalisasi hanya dari data latih agar validation/test tidak ikut bocor
    mean_ch = X_fit_cnn_raw.mean(axis=(0, 1, 2), keepdims=True)
    std_ch = X_fit_cnn_raw.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    X_fit_cnn = (X_fit_cnn_raw - mean_ch) / std_ch
    X_val_cnn = (X_val_cnn_raw - mean_ch) / std_ch
    X_te_cnn = (X_te_cnn_raw - mean_ch) / std_ch

    reg = regularizers.l2(1e-4)
    inp_cnn = layers.Input(shape=(IMG_SIZE_CNN, IMG_SIZE_CNN, 3), name="cnn_input")
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=reg, name="conv1")(inp_cnn)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35 * 0.5)(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=reg, name="conv2")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35 * 0.5)(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", kernel_regularizer=reg, name="conv3")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.35)(x)
    out_cnn = layers.Dense(3, activation="softmax")(x)
    cnn_model = models.Model(inp_cnn, out_cnn, name="Shuttlecock_CNN_Best")

    cnn_model.compile(
        optimizer=optimizers.SGD(learning_rate=0.008, momentum=0.9, nesterov=True),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cnn_cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True, mode="max"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=0),
    ]
    hist_cnn = cnn_model.fit(
        X_fit_cnn, y_fit, validation_data=(X_val_cnn, y_val), epochs=45, batch_size=32, callbacks=cnn_cbs, verbose=0
    )
    cnn_probs = cnn_model.predict(X_te_cnn, verbose=0)
    cnn_preds = np.argmax(cnn_probs, axis=1)
    cnn_val_acc = float(np.max(hist_cnn.history.get("val_accuracy", [0.0])))
    log(f"      Custom CNN selesai | Val Acc = {cnn_val_acc:.4f} | Test Acc = {accuracy_score(y_te, cnn_preds):.4f}")
    cnn_model.save(out_dir / "cnn_best.keras")
    np.savez(out_dir / "cnn_norm_stats.npz", mean_ch=mean_ch, std_ch=std_ch)

    # --- C. Model 3: Transfer Learning (ResNet50 Rotate p=0.5 + Dual-Pooling Head) ---
    log("[3/3] Melatih Transfer Learning ResNet50 (skema Rotate p=0.5, RMSprop)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        X_tl_orig = np.array(
            list(ex.map(lambda p: preprocess_tl_tensor(read_bgr(p), size=IMG_SIZE_TL), df_orig["path"])),
            dtype=np.float32,
        )
    if len(df_rot) == len(df_orig):
        with ThreadPoolExecutor(max_workers=8) as ex:
            X_tl_rot = np.array(
                list(ex.map(lambda p: preprocess_tl_tensor(read_bgr(p), size=IMG_SIZE_TL), df_rot["path"])),
                dtype=np.float32,
            )
        X_fit_tl = X_tl_rot[idx_fit].copy()
        mask = np.random.default_rng(SEED + 1).random(len(X_fit_tl)) < 0.5
        X_fit_tl[mask] = X_tl_orig[idx_fit][mask]
    else:
        X_fit_tl = X_tl_orig[idx_fit].copy()
    X_val_tl = X_tl_orig[idx_val].copy()
    X_te_tl = X_tl_orig[idx_te].copy()

    X_fit_tl_p = prep_resnet(X_fit_tl.copy())
    X_val_tl_p = prep_resnet(X_val_tl.copy())
    X_te_tl_p = prep_resnet(X_te_tl.copy())

    base_rn = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3))
    base_rn.trainable = False
    F_fit = base_rn.predict(X_fit_tl_p, batch_size=32, verbose=0)
    F_val = base_rn.predict(X_val_tl_p, batch_size=32, verbose=0)
    F_te = base_rn.predict(X_te_tl_p, batch_size=32, verbose=0)

    inp_f = layers.Input(shape=F_fit.shape[1:], name="ResNet50_feat_in")
    gap = layers.GlobalAveragePooling2D()(inp_f)
    gmp = layers.GlobalMaxPooling2D()(inp_f)
    h_tl = layers.Concatenate()([gap, gmp])
    h_tl = layers.LayerNormalization()(h_tl)
    h_tl = layers.Dropout(0.35)(h_tl)
    h_tl = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(h_tl)
    h_tl = layers.Dropout(0.35)(h_tl)
    out_tl = layers.Dense(3, activation="softmax")(h_tl)
    head_rn = models.Model(inp_f, out_tl, name="ResNet50_ClassifierHead")

    head_rn.compile(
        optimizer=optimizers.RMSprop(learning_rate=0.0008),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    tl_cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True, mode="max"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=0),
    ]
    hist_tl = head_rn.fit(
        F_fit, y_fit, validation_data=(F_val, y_val), epochs=35, batch_size=16, callbacks=tl_cbs, verbose=0
    )

    inp_img = layers.Input(shape=(IMG_SIZE_TL, IMG_SIZE_TL, 3), name="ResNet50_input")
    feat_map = base_rn(inp_img, training=False)
    full_tl = models.Model(inp_img, head_rn(feat_map), name="TransferLearning_ResNet50_Best")

    tl_probs = head_rn.predict(F_te, verbose=0)
    tl_preds = np.argmax(tl_probs, axis=1)
    tl_val_acc = float(np.max(hist_tl.history.get("val_accuracy", [0.0])))
    log(f"      ResNet50 selesai | Val Acc = {tl_val_acc:.4f} | Test Acc = {accuracy_score(y_te, tl_preds):.4f}")
    full_tl.save(out_dir / "tl_best.keras")

    # Simpan riwayat pelatihan (learning curves) dan cache prediksi data uji untuk simulasi threshold
    histories = {
        "cnn": {k: [float(v) for v in vals] for k, vals in hist_cnn.history.items()},
        "tl": {k: [float(v) for v in vals] for k, vals in hist_tl.history.items()},
    }
    (out_dir / "training_histories.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

    test_cache = []
    for pos, orig_idx in enumerate(idx_te):
        row_meta = df_orig.iloc[orig_idx]
        test_cache.append({
            "filename": row_meta["filename"],
            "actual": row_meta["target"],
            "svm_pred": CM_LABELS[int(svm_preds[pos])],
            "svm_conf": float(np.max(svm_probs[pos])),
            "cnn_pred": CM_LABELS[int(cnn_preds[pos])],
            "cnn_conf": float(np.max(cnn_probs[pos])),
            "tl_pred": CM_LABELS[int(tl_preds[pos])],
            "tl_conf": float(np.max(tl_probs[pos])),
        })
    (out_dir / "test_predictions_cache.json").write_text(json.dumps(test_cache, indent=2), encoding="utf-8")
    log("Seluruh artefak model berhasil disimpan.")


# ------------------------------------------------------------------------------
# 4. Inferensi 3 Model + Visualisasi Grad-CAM & Rekomendasi Quality Control
# ------------------------------------------------------------------------------

def scan_model_variants(model_dir):
    """Periksa ketersediaan artefak tiap varian Live Testing tanpa memuat bobot model."""
    mdir = Path(model_dir)
    status = {}
    for variant in LIVE_TEST_VARIANTS:
        art = mdir / variant["artifact"]
        ok = art.exists() and art.stat().st_size >= 64
        if ok and variant.get("norm_stats"):
            st_path = mdir / variant["norm_stats"]
            ok = st_path.exists() and st_path.stat().st_size >= 64
        status[variant["variant_id"]] = bool(ok)
    return status


def _strip_unknown_keras_keys(obj):
    """Hapus field config Keras versi baru agar model .keras tetap kompatibel lintas versi."""
    if isinstance(obj, dict):
        for key in ("quantization_config", "input_axes", "output_axes"):
            obj.pop(key, None)
        for val in obj.values():
            _strip_unknown_keras_keys(val)
    elif isinstance(obj, list):
        for val in obj:
            _strip_unknown_keras_keys(val)
    return obj


def _load_keras_model_compat(model_path):
    """Muat file .keras dengan fallback pembersihan config jika disimpan oleh versi Keras lebih baru."""
    import tempfile
    import zipfile
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except TypeError:
        with zipfile.ZipFile(model_path, "r") as zf:
            if "config.json" not in zf.namelist():
                raise
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            _strip_unknown_keras_keys(cfg)
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                (td_p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                for name in zf.namelist():
                    if name != "config.json":
                        out_item = td_p / name
                        out_item.parent.mkdir(parents=True, exist_ok=True)
                        out_item.write_bytes(zf.read(name))
                repacked = td_p / "compat_model.keras"
                with zipfile.ZipFile(repacked, "w") as out_z:
                    for item in td_p.rglob("*"):
                        if item.is_file() and item != repacked:
                            out_z.write(item, item.relative_to(td_p).as_posix())
                return tf.keras.models.load_model(repacked, compile=False)


def load_variant_bundle(model_dir, variant_id):
    """Muat satu varian Live Testing (model + statistik normalisasi) secara lazy.

    Mengembalikan dict {"spec", "model", "stats"} atau None bila artefak tidak tersedia/gagal dimuat.
    """
    mdir = Path(model_dir)
    spec = get_live_variant(variant_id)
    if spec is None:
        return None
    art = mdir / spec["artifact"]
    if not art.exists() or art.stat().st_size < 64:
        return None
    try:
        if spec["kind"] == "svm":
            bundle = joblib.load(art)
            if spec.get("filter"):
                bundle["filter"] = spec["filter"]
            if spec.get("strategy"):
                bundle["strategy"] = spec["strategy"]
            return {"spec": spec, "model": bundle, "stats": None}

        model = _load_keras_model_compat(art)
        stats = None
        if spec.get("norm_stats"):
            st_path = mdir / spec["norm_stats"]
            if st_path.exists():
                npz = np.load(st_path)
                stats = (npz["mean_ch"], npz["std_ch"])
        return {"spec": spec, "model": model, "stats": stats}
    except Exception:
        return None


def load_saved_models(model_dir):
    """Muat seluruh varian Live Testing yang tersedia dengan isolasi error per model.

    Mengembalikan kamus lama (svm/cnn/cnn_stats/tl) sekaligus `variants` berisi bundle per variant_id.
    """
    mdir = Path(model_dir)
    loaded = {
        "svm": None, "cnn": None, "cnn_stats": None, "tl": None,
        "svm_alt": None, "cnn_alt": None, "cnn_alt_stats": None, "tl_alt": None,
        "tl_lora": None, "cnn_lora": None, "cnn_lora_stats": None,
        "variants": {},
    }
    legacy_keys = {
        "klasik_canny_ovr_original": ("svm", None),
        "klasik_canny_ovo_original": ("svm_alt", None),
        "cnn_config4_original": ("cnn", "cnn_stats"),
        "cnn_config3_original": ("cnn_alt", "cnn_alt_stats"),
        "tl_resnet50_rotate": ("tl", None),
        "tl_vgg16_rotate": ("tl_alt", None),
        "lora_vgg16_original": ("tl_lora", None),
        "lora_cnn_config3_flip": ("cnn_lora", "cnn_lora_stats"),
    }
    for spec in LIVE_TEST_VARIANTS:
        vid = spec["variant_id"]
        bundle = load_variant_bundle(mdir, vid)
        if bundle is None:
            continue
        loaded["variants"][vid] = bundle
        if vid in legacy_keys:
            mk, sk = legacy_keys[vid]
            loaded[mk] = bundle["model"]
            if sk:
                loaded[sk] = bundle["stats"]
    return loaded


def _keras_preprocess_for_arch(arch, tensor):
    """Terapkan preprocessing ImageNet sesuai arsitektur backbone (ResNet50 / VGG16 / MobileNetV2)."""
    arch_l = str(arch or "").lower()
    if "vgg" in arch_l:
        from tensorflow.keras.applications.vgg16 import preprocess_input as prep
    elif "mobilenet" in arch_l:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as prep
    else:
        from tensorflow.keras.applications.resnet50 import preprocess_input as prep
    return prep(tensor.copy())


def predict_svm(img_bgr, svm_bundle, model_label=None, filter_mode=None):
    """Prediksi 1 citra menggunakan pipeline SVM (OvR/OvO) dengan filter Sobel/Canny."""
    pipe = svm_bundle["pipeline"]
    classes = svm_bundle.get("classes", CM_LABELS)
    fmode = filter_mode or svm_bundle.get("filter", "canny")
    strategy = str(svm_bundle.get("strategy", "ovr")).lower()
    feats = extract_classical_features(img_bgr, mode=fmode).reshape(1, -1)
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(feats)[0]
    else:
        scores = pipe.decision_function(feats)[0]
        if np.ndim(scores) == 0:
            scores = np.array([-float(scores), float(scores)])
        exp_s = np.exp(scores - np.max(scores))
        probs = exp_s / exp_s.sum()
    idx = int(np.argmax(probs))
    return {
        "model": model_label or f"Klasik (SVM {fmode.title()} {strategy.upper()})",
        "pred_label": str(classes[idx]),
        "confidence": float(probs[idx]),
        "probs": {str(classes[i]): float(probs[i]) for i in range(len(classes))},
    }


def predict_keras_variant(img_bgr, keras_model, stats, spec):
    """Prediksi 1 citra untuk varian CNN, TL, CNN+LoRA, atau TL+LoRA sesuai spesifikasi katalog."""
    kind = spec["kind"]
    input_size = int(spec.get("input_size", IMG_SIZE_CNN))
    if kind in ("cnn", "cnn_lora"):
        tensor = preprocess_cnn_tensor(img_bgr, size=input_size)[np.newaxis, ...].astype(np.float32)
        if stats is not None:
            mean_ch, std_ch = stats
            tensor = (tensor - mean_ch) / std_ch
    else:
        tensor = preprocess_tl_tensor(img_bgr, size=input_size)[np.newaxis, ...].astype(np.float32)
        tensor = _keras_preprocess_for_arch(spec.get("arch", "resnet50"), tensor)
    probs = keras_model.predict(tensor, verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        "model": spec.get("full_label") or spec.get("label") or "Model Keras",
        "pred_label": CM_LABELS[idx],
        "confidence": float(probs[idx]),
        "probs": {CM_LABELS[i]: float(probs[i]) for i in range(len(CM_LABELS))},
        "input_tensor": tensor,
        "pred_index": idx,
        "variant_id": spec["variant_id"],
        "approach": spec["approach"],
        "variant_label": spec["label"],
    }


def predict_variant(img_bgr, bundle):
    """Prediksi 1 citra memakai bundle varian dari load_variant_bundle()."""
    spec = bundle["spec"]
    if spec["kind"] == "svm":
        res = predict_svm(
            img_bgr, bundle["model"], model_label=spec.get("full_label"), filter_mode=spec.get("filter")
        )
        res["variant_id"] = spec["variant_id"]
        res["approach"] = spec["approach"]
        res["variant_label"] = spec["label"]
        return res
    return predict_keras_variant(img_bgr, bundle["model"], bundle.get("stats"), spec)


def predict_cnn(img_bgr, cnn_model, cnn_stats, model_label=None, variant_id=None, approach=None):
    """Prediksi 1 citra menggunakan Custom CNN (kompatibilitas pemanggil lama)."""
    mean_ch, std_ch = cnn_stats
    tensor = preprocess_cnn_tensor(img_bgr, size=IMG_SIZE_CNN)[np.newaxis, ...]
    tensor_norm = (tensor - mean_ch) / std_ch
    probs = cnn_model.predict(tensor_norm, verbose=0)[0]
    idx = int(np.argmax(probs))
    res = {
        "model": model_label or "Deep Learning (Custom CNN)",
        "pred_label": CM_LABELS[idx],
        "confidence": float(probs[idx]),
        "probs": {CM_LABELS[i]: float(probs[i]) for i in range(len(CM_LABELS))},
        "input_tensor": tensor_norm,
        "pred_index": idx,
    }
    if variant_id:
        res["variant_id"] = variant_id
    if approach:
        res["approach"] = approach
    return res


def predict_tl(img_bgr, tl_model, model_label=None, arch="resnet50", variant_id=None, approach=None):
    """Prediksi 1 citra menggunakan Transfer Learning (kompatibilitas pemanggil lama)."""
    tensor = preprocess_tl_tensor(img_bgr, size=IMG_SIZE_TL)[np.newaxis, ...]
    tensor_prep = _keras_preprocess_for_arch(arch, tensor)
    probs = tl_model.predict(tensor_prep, verbose=0)[0]
    idx = int(np.argmax(probs))
    res = {
        "model": model_label or "Transfer Learning (ResNet50)",
        "pred_label": CM_LABELS[idx],
        "confidence": float(probs[idx]),
        "probs": {CM_LABELS[i]: float(probs[i]) for i in range(len(CM_LABELS))},
        "input_tensor": tensor_prep,
        "pred_index": idx,
    }
    if variant_id:
        res["variant_id"] = variant_id
    if approach:
        res["approach"] = approach
    return res


def _find_feature_tensor(keras_model, tf):
    """Cari tensor peta fitur 4D terakhir: Conv2D top-level atau output nested backbone."""
    conv_layers = [l for l in getattr(keras_model, "layers", []) if isinstance(l, tf.keras.layers.Conv2D)]
    if conv_layers:
        return conv_layers[-1].output, None
    for layer in getattr(keras_model, "layers", []):
        try:
            out_shape = tuple(layer.output.shape)
        except Exception:
            out_shape = getattr(layer, "output_shape", None)
        if isinstance(layer, tf.keras.Model) and isinstance(out_shape, tuple) and len(out_shape) == 4:
            return layer.output, layer
    return None, None


def compute_gradcam_overlay(img_bgr, keras_model, input_tensor, class_idx):
    """Grad-CAM generik untuk model Keras CNN/TL/LoRA (kompatibel Keras 2 & 3)."""
    import tensorflow as tf

    try:
        conv_tensor, _ = _find_feature_tensor(keras_model, tf)
        if conv_tensor is None:
            return None
        grad_model = tf.keras.models.Model(
            inputs=keras_model.input,
            outputs=[conv_tensor, keras_model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(tf.cast(input_tensor, tf.float32), training=False)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(tf.multiply(pooled, conv_out[0]), axis=-1)
        heatmap = np.maximum(heatmap.numpy(), 0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return overlay_heatmap_on_rgb(img_bgr, heatmap)
    except Exception:
        return None


def compute_cnn_gradcam(img_bgr, cnn_model, input_tensor, class_idx):
    """Alias kompatibilitas: Grad-CAM untuk Custom CNN."""
    return compute_gradcam_overlay(img_bgr, cnn_model, input_tensor, class_idx)


def compute_tl_activation_map(img_bgr, tl_model, input_tensor):
    """Hitung peta aktivasi spasial backbone TL sebagai fallback bila Grad-CAM gagal."""
    import tensorflow as tf

    try:
        _, backbone = _find_feature_tensor(tl_model, tf)
        if backbone is None:
            return None
        feat = backbone(tf.cast(input_tensor, tf.float32), training=False)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        feat_np = feat.numpy()[0]
        act_map = np.mean(np.maximum(feat_np, 0), axis=-1)
        if act_map.max() > 0:
            act_map /= act_map.max()
        return overlay_heatmap_on_rgb(img_bgr, act_map)
    except Exception:
        return None


def overlay_heatmap_on_rgb(img_bgr, heatmap, out_size=224, alpha=0.45):
    """Tempelkan heatmap normalisasi [0, 1] di atas citra RGB shuttlecock."""
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (out_size, out_size))
    hm_resized = cv2.resize(heatmap, (out_size, out_size))
    hm_uint8 = np.uint8(255 * np.clip(hm_resized, 0, 1))
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_color_rgb = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, hm_color_rgb, alpha, 0)
    return blended


def get_qc_recommendation(pred_label, confidence, threshold=0.65):
    """Terjemahkan label prediksi dan keyakinan model menjadi keputusan quality control."""
    if confidence < threshold:
        return {
            "status": "Perlu Verifikasi Manual",
            "tindakan": "Skor keyakinan di bawah ambang batas. Arahkan ke inspeksi visual petugas QC.",
            "level": "warning",
        }
    if pred_label == "Layak":
        return {
            "status": "Lolos (Siap Pertandingan / Latihan)",
            "tindakan": "Kondisi bulu utuh dan simetris. Masuk kelompok shuttlecock utama.",
            "level": "success",
        }
    if pred_label == "Cukup Layak":
        return {
            "status": "Layak Terbatas (Khusus Latihan)",
            "tindakan": "Terdapat keausan ringan pada bulu. Gunakan untuk sesi latihan atau pemanasan.",
            "level": "info",
        }
    return {
        "status": "Tidak Layak (Afkir / Sortir Keluar)",
        "tindakan": "Bulu patah atau bentuk tidak simetris. Pisahkan dari stok pakai.",
        "level": "error",
    }


# ------------------------------------------------------------------------------
# 5. Manajemen Cache Persisten (Riwayat Live Testing & Gambar di Disk)
# ------------------------------------------------------------------------------

def compute_image_hash(img_bgr):
    """Hasilkan hash SHA-1 ringkas (12 karakter) untuk deduplikasi dan cache inferensi."""
    import hashlib

    small = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    return hashlib.sha1(small.tobytes()).hexdigest()[:12]


def _serialize_preds(preds):
    """Bersihkan output prediksi dari objek tensor numpy sebelum disimpan ke JSON."""
    clean = []
    for p in preds:
        item = {
            "model": str(p["model"]),
            "pred_label": str(p["pred_label"]),
            "confidence": float(p["confidence"]),
            "probs": {str(k): float(v) for k, v in p["probs"].items()},
        }
        for opt_key in ("variant_id", "approach", "variant_label"):
            if p.get(opt_key):
                item[opt_key] = str(p[opt_key])
        clean.append(item)
    return clean


def load_live_cache_history(model_dir):
    """Muat daftar riwayat pengujian live dari disk (live_history.json)."""
    hist_path = Path(model_dir) / "live_history.json"
    if not hist_path.exists():
        return []
    try:
        items = json.loads(hist_path.read_text(encoding="utf-8"))
        return [it for it in items if Path(it.get("img_path", "")).exists()]
    except Exception:
        return []


def save_live_cache_entry(
    model_dir,
    img_bgr,
    filename,
    source_mode,
    preds,
    actual_label=None,
    max_items=40,
    existing_id=None,
):
    """Simpan gambar dan hasil prediksi ke disk cache agar tahan perpindahan halaman dan refresh."""
    from datetime import datetime

    mdir = Path(model_dir)
    cache_dir = mdir / "live_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hist_path = mdir / "live_history.json"

    entry_id = existing_id if existing_id else compute_image_hash(img_bgr)
    img_path = cache_dir / f"{entry_id}.jpg"
    if not img_path.exists():
        cv2.imwrite(str(img_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    clean_preds = _serialize_preds(preds)
    history = load_live_cache_history(mdir)

    # Jika entri yang sama sudah ada di cache, gabungkan hasil model baru tanpa membuat duplikat
    existing_preds_map = {}
    existing_item = None
    filtered = []
    for item in history:
        if item.get("id") == entry_id:
            existing_item = item
            for ep in item.get("preds", []):
                existing_preds_map[ep["model"]] = ep
        else:
            filtered.append(item)

    for cp in clean_preds:
        existing_preds_map[cp["model"]] = cp

    merged_preds = list(existing_preds_map.values())
    primary = clean_preds[0] if clean_preds else (merged_preds[0] if merged_preds else None)

    entry = {
        "id": entry_id,
        "timestamp": existing_item["timestamp"] if (existing_id and existing_item) else datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": str(filename),
        "source": str(source_mode),
        "actual": actual_label,
        "img_path": str(img_path),
        "primary_model": primary["model"] if primary else "-",
        "primary_pred": primary["pred_label"] if primary else "-",
        "primary_conf": primary["confidence"] if primary else 0.0,
        "preds": merged_preds,
    }

    updated = [entry] + filtered[: max_items - 1]
    hist_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry, updated


def clear_live_cache_history(model_dir):
    """Hapus seluruh riwayat dan berkas gambar di cache pengujian live."""
    mdir = Path(model_dir)
    hist_path = mdir / "live_history.json"
    cache_dir = mdir / "live_cache"
    if hist_path.exists():
        hist_path.unlink()
    if cache_dir.exists():
        for f in cache_dir.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
