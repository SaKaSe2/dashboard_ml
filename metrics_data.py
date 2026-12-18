"""Data metrik evaluasi dan konstanta proyek klasifikasi kelayakan shuttlecock.

Seluruh angka evaluasi bersumber langsung dari output eksekusi notebook
Klasik (SVM), Deep Learning (Custom CNN), Transfer Learning (ResNet50, VGG16, MobileNetV2),
dan eksperimen LoRA (CNN + LoRA serta TL + LoRA).

Lihat METRICS_PROVENANCE dan LORA_PROVENANCE untuk asal angka serta status protokol evaluasinya.
Jalankan `python tools/check_metrics.py` untuk memverifikasi konsistensi internal modul ini.
"""

import pandas as pd

# Urutan kelas sesuai LabelEncoder (alfabetis) dan urutan tampilan laporan
CM_LABELS = ["Cukup Layak", "Layak", "Tidak Layak"]
CLASS_ORDER = ["Layak", "Cukup Layak", "Tidak Layak"]
DATASET_CLASSES = ["Bagus", "Sedang", "Rusak"]
LABEL_MAP = {"Bagus": "Layak", "Sedang": "Cukup Layak", "Rusak": "Tidak Layak"}
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

SEED = 42
IMG_SIZE_KLASIK = 128
IMG_SIZE_CNN = 64
IMG_SIZE_TL = 128

# Proporsi data latih yang dipisahkan sebagai validation set internal.
# Validation set ini dipakai EarlyStopping & ReduceLROnPlateau, sedangkan test set (101 citra)
# hanya dipakai sekali untuk evaluasi akhir agar tidak terjadi kebocoran data.
VAL_RATIO = 0.20

# Link folder publik Google Drive untuk dataset (Original, Flip, Rotate)
DRIVE_DATASET_URLS = {
    "Original": "https://drive.google.com/drive/folders/1laiwA8raepAEyOdg9557zce10dHlM7X6?usp=drive_link",
    "Flip": "https://drive.google.com/drive/folders/1vXe9vUB_UWaLTuqKQ1J0q_jT7MW6pEso?usp=drive_link",
    "Rotate": "https://drive.google.com/drive/folders/1m5f2tXP8ePAOqU1EuEjLRaPAd98vKFdI?usp=drive_link",
}

DRIVE_DATASET_IDS = {
    "Original": "1laiwA8raepAEyOdg9557zce10dHlM7X6",
    "Flip": "1vXe9vUB_UWaLTuqKQ1J0q_jT7MW6pEso",
    "Rotate": "1m5f2tXP8ePAOqU1EuEjLRaPAd98vKFdI",
}

# Link folder penyimpanan model permanen di Google Drive (akses Editor)
DRIVE_MODEL_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1Wyah2ugGKDyeGPM21rt1wQKdQctmua5Y?usp=drive_link"
)
DRIVE_MODEL_FOLDER_ID = "1Wyah2ugGKDyeGPM21rt1wQKdQctmua5Y"

# Daftar file artefak model yang disinkronkan ke folder Drive.
# 7 file pertama adalah artefak legacy (3 pendekatan); 5 artefak berikutnya adalah
# varian pembanding Live Testing (diunggah oleh notebook Model/live_testing) dan
# live_models_meta.json berisi ringkasan hasil pelatihannya.
MODEL_ARTIFACT_FILES = [
    "svm_best.joblib",
    "svm_alt.joblib",
    "cnn_best.keras",
    "cnn_norm_stats.npz",
    "cnn_alt.keras",
    "cnn_alt_norm_stats.npz",
    "tl_best.keras",
    "tl_alt.keras",
    "tl_lora_best.keras",
    "cnn_lora_best.keras",
    "cnn_lora_norm_stats.npz",
    "live_models_meta.json",
    "training_histories.json",
    "pca_2d_coords.npz",
    "test_predictions_cache.json",
]

APPROACH_ORDER = [
    "Klasik (SVM)",
    "Deep Learning (CNN)",
    "Transfer Learning",
    "LoRA",
]

# Provenans angka: mencatat asal dan protokol evaluasi agar angka tidak "diam-diam" usang.
# Setelah eksperimen dijalankan ulang dengan protokol VAL_RATIO, perbarui tabel di bawah dan
# ubah STATUS ke "final".
METRICS_PROVENANCE = {
    "sumber": {
        "Klasik (SVM)": "255,259,265_Machine_Learning_7D (1).ipynb - Bab I",
        "Deep Learning (CNN)": "255,259,265_Machine_Learning_7D (1).ipynb - Bab II",
        "Transfer Learning": "Machine_Learning_7D_Transfer_Learning.ipynb",
    },
    "protokol_split": "Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji.",
    "status": "legacy",
    "catatan": (
        "Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan "
        "ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang "
        "pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'."
    ),
}

# Statistik EDA dataset mentah (501 citra)
EDA_SUMMARY = {
    "total_images": 501,
    "train_count": 400,
    "test_count": 101,
    "train_ratio": 0.80,
    "test_ratio": 0.20,
    "classes_count": {"Layak": 167, "Cukup Layak": 167, "Tidak Layak": 167},
    "train_dist": {"Layak": 133, "Cukup Layak": 134, "Tidak Layak": 133},
    "test_dist": {"Layak": 34, "Cukup Layak": 33, "Tidak Layak": 34},
    "extension_by_class": [
        {"Kelas": "Layak (Bagus)", ".jpg": 145, ".heic": 22, ".heif": 0, "Total": 167},
        {"Kelas": "Cukup Layak (Sedang)", ".jpg": 81, ".heic": 86, ".heif": 0, "Total": 167},
        {"Kelas": "Tidak Layak (Rusak)", ".jpg": 69, ".heic": 97, ".heif": 1, "Total": 167},
    ],
    "raw_stats": [
        {"Metrik": "Lebar (px)", "Mean": 2476.14, "Std": 686.92, "Min": 941.0, "Q1": 2296.0, "Median": 2296.0, "Q3": 2304.0, "Max": 4592.0},
        {"Metrik": "Tinggi (px)", "Mean": 3881.23, "Std": 919.37, "Min": 1152.0, "Q1": 4080.0, "Median": 4080.0, "Q3": 4096.0, "Max": 8160.0},
        {"Metrik": "Brightness (0-255)", "Mean": 128.98, "Std": 9.75, "Min": 98.69, "Q1": 123.53, "Median": 131.24, "Q3": 133.83, "Max": 185.45},
        {"Metrik": "Contrast (Std Dev)", "Mean": 35.29, "Std": 5.01, "Min": 22.58, "Q1": 31.12, "Median": 36.56, "Q3": 38.17, "Max": 47.82},
    ],
    "top_resolutions": [
        {"Resolusi": "2296 x 4080", "Jumlah": 219},
        {"Resolusi": "2304 x 4096", "Jumlah": 184},
        {"Resolusi": "4080 x 2296", "Jumlah": 31},
        {"Resolusi": "4096 x 2304", "Jumlah": 21},
        {"Resolusi": "1536 x 2752", "Jumlah": 13},
        {"Resolusi": "Lainnya", "Jumlah": 33},
    ],
}

# Hasil Pendekatan I: Machine Learning Klasik (SVM) sesuai notebook Colab saat ini
KLASIK_TABLES = {
    "Original": [
        {"Filter": "Canny", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "scale", "PCA Comps": 122, "CV F1-macro": 0.6427, "Train Acc": 0.9950, "Accuracy": 0.6931, "Precision (macro)": 0.6925, "Recall (macro)": 0.6928, "F1 (macro)": 0.6926, "Waktu (s)": 10.83},
        {"Filter": "Canny", "Strategi": "OvO", "Kernel": "rbf", "Best C": 50, "Best Gamma": "scale", "PCA Comps": 122, "CV F1-macro": 0.6337, "Train Acc": 1.0000, "Accuracy": 0.6832, "Precision (macro)": 0.6826, "Recall (macro)": 0.6830, "F1 (macro)": 0.6824, "Waktu (s)": 11.02},
        {"Filter": "Sobel", "Strategi": "OvO", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 202, "CV F1-macro": 0.6441, "Train Acc": 1.0000, "Accuracy": 0.6733, "Precision (macro)": 0.6707, "Recall (macro)": 0.6726, "F1 (macro)": 0.6716, "Waktu (s)": 15.23},
        {"Filter": "Sobel", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 202, "CV F1-macro": 0.6557, "Train Acc": 1.0000, "Accuracy": 0.6535, "Precision (macro)": 0.6476, "Recall (macro)": 0.6524, "F1 (macro)": 0.6487, "Waktu (s)": 13.01},
    ],
    "Flip": [
        {"Filter": "Sobel", "Strategi": "OvO", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 202, "CV F1-macro": 0.6413, "Train Acc": 1.0000, "Accuracy": 0.5149, "Precision (macro)": 0.5181, "Recall (macro)": 0.5160, "F1 (macro)": 0.5029, "Waktu (s)": 11.65},
        {"Filter": "Sobel", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 202, "CV F1-macro": 0.6502, "Train Acc": 1.0000, "Accuracy": 0.5149, "Precision (macro)": 0.5053, "Recall (macro)": 0.5160, "F1 (macro)": 0.4929, "Waktu (s)": 12.08},
        {"Filter": "Canny", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "scale", "PCA Comps": 123, "CV F1-macro": 0.6356, "Train Acc": 0.9925, "Accuracy": 0.4554, "Precision (macro)": 0.4663, "Recall (macro)": 0.4537, "F1 (macro)": 0.4523, "Waktu (s)": 12.08},
        {"Filter": "Canny", "Strategi": "OvO", "Kernel": "rbf", "Best C": 50, "Best Gamma": "scale", "PCA Comps": 123, "CV F1-macro": 0.6389, "Train Acc": 1.0000, "Accuracy": 0.3960, "Precision (macro)": 0.4348, "Recall (macro)": 0.3963, "F1 (macro)": 0.4042, "Waktu (s)": 11.20},
    ],
    "Rotate": [
        {"Filter": "Sobel", "Strategi": "OvO", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 203, "CV F1-macro": 0.6037, "Train Acc": 1.0000, "Accuracy": 0.6733, "Precision (macro)": 0.6679, "Recall (macro)": 0.6720, "F1 (macro)": 0.6691, "Waktu (s)": 11.13},
        {"Filter": "Sobel", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 203, "CV F1-macro": 0.5920, "Train Acc": 1.0000, "Accuracy": 0.6733, "Precision (macro)": 0.6647, "Recall (macro)": 0.6714, "F1 (macro)": 0.6636, "Waktu (s)": 12.47},
        {"Filter": "Canny", "Strategi": "OvO", "Kernel": "rbf", "Best C": 10, "Best Gamma": "scale", "PCA Comps": 128, "CV F1-macro": 0.5938, "Train Acc": 0.9875, "Accuracy": 0.6634, "Precision (macro)": 0.6630, "Recall (macro)": 0.6625, "F1 (macro)": 0.6605, "Waktu (s)": 11.74},
        {"Filter": "Canny", "Strategi": "OvR", "Kernel": "rbf", "Best C": 10, "Best Gamma": "0.001", "PCA Comps": 128, "CV F1-macro": 0.5886, "Train Acc": 0.9825, "Accuracy": 0.6238, "Precision (macro)": 0.6186, "Recall (macro)": 0.6224, "F1 (macro)": 0.6171, "Waktu (s)": 12.31},
    ],
}

KLASIK_CV_SCORES = {
    "Original": {"model": "Canny + SVM OvR", "scope": "Seluruh Data Original (N=501)", "folds": [0.6238, 0.5800, 0.6900, 0.6300, 0.7300], "mean": 0.6508, "std": 0.0529},
    "Flip": {"model": "Sobel + SVM OvO", "scope": "Data Latih Flip (n=400)", "folds": [0.7125, 0.6500, 0.6125, 0.5875, 0.6500], "mean": 0.6425, "std": 0.0423},
    "Rotate": {"model": "Sobel + SVM OvO", "scope": "Data Latih Rotate (n=400)", "folds": [0.6625, 0.5500, 0.5500, 0.6250, 0.6375], "mean": 0.6050, "std": 0.0465},
}

# Hasil Pendekatan II: Deep Learning (Custom CNN)
DL_TABLES = {
    "Original": [
        {"Konfigurasi": "Config 4 (SGD Nesterov - BS 32)", "Optimizer": "SGD", "Learning Rate": 0.0080, "Batch Size": 32, "Dropout": 0.35, "Best Epoch": 37, "Train Acc": 0.9825, "Accuracy": 0.7624, "Precision (macro)": 0.7692, "Recall (macro)": 0.7632, "F1 (macro)": 0.7596, "Waktu (s)": 21.10},
        {"Konfigurasi": "Config 3 (AdamW - Regularized)", "Optimizer": "AdamW", "Learning Rate": 0.0010, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 28, "Train Acc": 0.9300, "Accuracy": 0.7327, "Precision (macro)": 0.7326, "Recall (macro)": 0.7323, "F1 (macro)": 0.7324, "Waktu (s)": 22.49},
        {"Konfigurasi": "Config 5 (SGD Nesterov - BS 16)", "Optimizer": "SGD", "Learning Rate": 0.0050, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 24, "Train Acc": 0.9100, "Accuracy": 0.7228, "Precision (macro)": 0.7219, "Recall (macro)": 0.7225, "F1 (macro)": 0.7218, "Waktu (s)": 18.47},
        {"Konfigurasi": "Config 2 (RMSprop - LR 8e-4)", "Optimizer": "RMSprop", "Learning Rate": 0.0008, "Batch Size": 16, "Dropout": 0.35, "Best Epoch": 22, "Train Acc": 0.9950, "Accuracy": 0.7228, "Precision (macro)": 0.7216, "Recall (macro)": 0.7222, "F1 (macro)": 0.7216, "Waktu (s)": 18.29},
        {"Konfigurasi": "Config 1 (Baseline - Adam)", "Optimizer": "Adam", "Learning Rate": 0.0010, "Batch Size": 32, "Dropout": 0.40, "Best Epoch": 21, "Train Acc": 0.8675, "Accuracy": 0.7129, "Precision (macro)": 0.7080, "Recall (macro)": 0.7121, "F1 (macro)": 0.7081, "Waktu (s)": 17.39},
    ],
    "Flip": [
        {"Konfigurasi": "Config 4 (SGD Nesterov - BS 32)", "Optimizer": "SGD", "Learning Rate": 0.0080, "Batch Size": 32, "Dropout": 0.35, "Best Epoch": 17, "Train Acc": 0.8125, "Accuracy": 0.7030, "Precision (macro)": 0.7041, "Recall (macro)": 0.7014, "F1 (macro)": 0.6971, "Waktu (s)": 15.69},
        {"Konfigurasi": "Config 2 (RMSprop - LR 8e-4)", "Optimizer": "RMSprop", "Learning Rate": 0.0008, "Batch Size": 16, "Dropout": 0.35, "Best Epoch": 25, "Train Acc": 0.9900, "Accuracy": 0.6931, "Precision (macro)": 0.7002, "Recall (macro)": 0.6919, "F1 (macro)": 0.6894, "Waktu (s)": 23.54},
        {"Konfigurasi": "Config 5 (SGD Nesterov - BS 16)", "Optimizer": "SGD", "Learning Rate": 0.0050, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 30, "Train Acc": 0.8350, "Accuracy": 0.6931, "Precision (macro)": 0.6998, "Recall (macro)": 0.6916, "F1 (macro)": 0.6885, "Waktu (s)": 25.53},
        {"Konfigurasi": "Config 3 (AdamW - Regularized)", "Optimizer": "AdamW", "Learning Rate": 0.0010, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 14, "Train Acc": 0.8500, "Accuracy": 0.6733, "Precision (macro)": 0.6712, "Recall (macro)": 0.6717, "F1 (macro)": 0.6684, "Waktu (s)": 16.91},
        {"Konfigurasi": "Config 1 (Baseline - Adam)", "Optimizer": "Adam", "Learning Rate": 0.0010, "Batch Size": 32, "Dropout": 0.40, "Best Epoch": 23, "Train Acc": 0.8475, "Accuracy": 0.6733, "Precision (macro)": 0.6787, "Recall (macro)": 0.6717, "F1 (macro)": 0.6682, "Waktu (s)": 17.28},
    ],
    "Rotate": [
        {"Konfigurasi": "Config 4 (SGD Nesterov - BS 32)", "Optimizer": "SGD", "Learning Rate": 0.0080, "Batch Size": 32, "Dropout": 0.35, "Best Epoch": 25, "Train Acc": 0.9100, "Accuracy": 0.7525, "Precision (macro)": 0.7543, "Recall (macro)": 0.7528, "F1 (macro)": 0.7528, "Waktu (s)": 17.47},
        {"Konfigurasi": "Config 5 (SGD Nesterov - BS 16)", "Optimizer": "SGD", "Learning Rate": 0.0050, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 24, "Train Acc": 0.9200, "Accuracy": 0.7327, "Precision (macro)": 0.7323, "Recall (macro)": 0.7326, "F1 (macro)": 0.7324, "Waktu (s)": 19.07},
        {"Konfigurasi": "Config 2 (RMSprop - LR 8e-4)", "Optimizer": "RMSprop", "Learning Rate": 0.0008, "Batch Size": 16, "Dropout": 0.35, "Best Epoch": 16, "Train Acc": 0.9325, "Accuracy": 0.7129, "Precision (macro)": 0.7115, "Recall (macro)": 0.7124, "F1 (macro)": 0.7116, "Waktu (s)": 16.72},
        {"Konfigurasi": "Config 1 (Baseline - Adam)", "Optimizer": "Adam", "Learning Rate": 0.0010, "Batch Size": 32, "Dropout": 0.40, "Best Epoch": 15, "Train Acc": 0.8075, "Accuracy": 0.6931, "Precision (macro)": 0.6916, "Recall (macro)": 0.6925, "F1 (macro)": 0.6919, "Waktu (s)": 14.47},
        {"Konfigurasi": "Config 3 (AdamW - Regularized)", "Optimizer": "AdamW", "Learning Rate": 0.0010, "Batch Size": 16, "Dropout": 0.40, "Best Epoch": 10, "Train Acc": 0.7800, "Accuracy": 0.6832, "Precision (macro)": 0.6864, "Recall (macro)": 0.6824, "F1 (macro)": 0.6837, "Waktu (s)": 14.48},
    ],
}

# Hasil Pendekatan III: Transfer Learning (notebook Machine_Learning_7D_Transfer_Learning.ipynb)
TL_TABLES = {
    "Original": [
        {"Arsitektur": "ResNet50", "Total Params": 24120707, "Trainable Head": 532995, "Optimizer": "RMSprop (LR=0.0008)", "Best Epoch": 10, "Train Acc": 0.8150, "Accuracy": 0.7129, "Precision (macro)": 0.7307, "Recall (macro)": 0.7136, "F1 (macro)": 0.7077, "Waktu (s)": 64.30},
        {"Arsitektur": "MobileNetV2", "Total Params": 2591299, "Trainable Head": 333315, "Optimizer": "SGD (LR=0.005)", "Best Epoch": 35, "Train Acc": 0.9200, "Accuracy": 0.7030, "Precision (macro)": 0.6970, "Recall (macro)": 0.7020, "F1 (macro)": 0.6957, "Waktu (s)": 24.35},
        {"Arsitektur": "VGG16", "Total Params": 14848323, "Trainable Head": 133635, "Optimizer": "Adam (LR=0.001)", "Best Epoch": 11, "Train Acc": 0.7575, "Accuracy": 0.6931, "Precision (macro)": 0.6910, "Recall (macro)": 0.6919, "F1 (macro)": 0.6908, "Waktu (s)": 101.89},
    ],
    "Flip": [
        {"Arsitektur": "VGG16", "Total Params": 14848323, "Trainable Head": 133635, "Optimizer": "Adam (LR=0.001)", "Best Epoch": 22, "Train Acc": 0.8025, "Accuracy": 0.7228, "Precision (macro)": 0.7187, "Recall (macro)": 0.7222, "F1 (macro)": 0.7188, "Waktu (s)": 101.91},
        {"Arsitektur": "ResNet50", "Total Params": 24120707, "Trainable Head": 532995, "Optimizer": "RMSprop (LR=0.0008)", "Best Epoch": 13, "Train Acc": 0.8525, "Accuracy": 0.7129, "Precision (macro)": 0.7106, "Recall (macro)": 0.7124, "F1 (macro)": 0.7112, "Waktu (s)": 44.67},
        {"Arsitektur": "MobileNetV2", "Total Params": 2591299, "Trainable Head": 333315, "Optimizer": "SGD (LR=0.005)", "Best Epoch": 29, "Train Acc": 0.9100, "Accuracy": 0.7030, "Precision (macro)": 0.7017, "Recall (macro)": 0.7011, "F1 (macro)": 0.6941, "Waktu (s)": 30.70},
    ],
    "Rotate": [
        {"Arsitektur": "ResNet50", "Total Params": 24120707, "Trainable Head": 532995, "Optimizer": "RMSprop (LR=0.0008)", "Best Epoch": 16, "Train Acc": 0.8775, "Accuracy": 0.7426, "Precision (macro)": 0.7410, "Recall (macro)": 0.7427, "F1 (macro)": 0.7405, "Waktu (s)": 47.58},
        {"Arsitektur": "VGG16", "Total Params": 14848323, "Trainable Head": 133635, "Optimizer": "Adam (LR=0.001)", "Best Epoch": 16, "Train Acc": 0.8100, "Accuracy": 0.7327, "Precision (macro)": 0.7331, "Recall (macro)": 0.7317, "F1 (macro)": 0.7315, "Waktu (s)": 98.33},
        {"Arsitektur": "MobileNetV2", "Total Params": 2591299, "Trainable Head": 333315, "Optimizer": "SGD (LR=0.005)", "Best Epoch": 18, "Train Acc": 0.7900, "Accuracy": 0.6733, "Precision (macro)": 0.6764, "Recall (macro)": 0.6711, "F1 (macro)": 0.6653, "Waktu (s)": 20.71},
    ],
}

# ------------------------------------------------------------------------------
# Pendekatan IV: LoRA — Low-Rank Adaptation (sumber: 255,259,265_Machine Learning 7D (2).docx)
# ------------------------------------------------------------------------------

# Konfigurasi adapter LoRA yang dipakai pada seluruh eksperimen CNN+LoRA dan TL+LoRA.
LORA_CONFIG = {
    "rank": 8,
    "alpha": 16,
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "batch_size": 16,
    "weight_decay": 0.001,
}

# CNN + LoRA: adapter dipasang pada model CNN terbaik tiap skema dataset.
# Satu baris per dataset (model terbaik yang diuji dengan LoRA).
LORA_CNN_TABLES = {
    "Original": [
        {
            "Konfigurasi": "Config 5 + LoRA (r=8, alpha=16)",
            "Basis": "CNN Config 5 (SGD Nesterov - BS 16)",
            "Optimizer": "AdamW (LoRA)",
            "Learning Rate": 0.001,
            "Batch Size": 16,
            "Best Epoch": 1,
            "Train Acc": 0.8975,
            "Accuracy": 0.6931,
            "Precision (macro)": 0.6941,
            "Recall (macro)": 0.6922,
            "F1 (macro)": 0.6923,
            "Parameter Dilatih": 75873,
            "Persentase Parameter": "6,23%",
            "Waktu (s)": 80.75,
        },
    ],
    "Flip": [
        {
            "Konfigurasi": "Config 3 + LoRA (r=8, alpha=16)",
            "Basis": "CNN Config 3 (AdamW - Regularized)",
            "Optimizer": "AdamW (LoRA)",
            "Learning Rate": 0.001,
            "Batch Size": 16,
            "Best Epoch": 10,
            "Train Acc": 0.9950,
            "Accuracy": 0.7228,
            "Precision (macro)": 0.7225,
            "Recall (macro)": 0.7225,
            "F1 (macro)": 0.7224,
            "Parameter Dilatih": 75873,
            "Persentase Parameter": "6,23%",
            "Waktu (s)": 122.14,
        },
    ],
    "Rotate": [
        {
            "Konfigurasi": "Config 5 + LoRA (r=8, alpha=16)",
            "Basis": "CNN Config 5 (SGD Nesterov - BS 16)",
            "Optimizer": "AdamW (LoRA)",
            "Learning Rate": 0.001,
            "Batch Size": 16,
            "Best Epoch": 1,
            "Train Acc": 0.9050,
            "Accuracy": 0.6832,
            "Precision (macro)": 0.6820,
            "Recall (macro)": 0.6827,
            "F1 (macro)": 0.6822,
            "Parameter Dilatih": 75873,
            "Persentase Parameter": "6,23%",
            "Waktu (s)": 77.95,
        },
    ],
}

# TL + LoRA: detail terukur hanya untuk VGG16 (satu-satunya arsitektur yang tabel
# metrik lengkapnya dilaporkan). Arsitektur lain tersedia pada LORA_TL_DELTA.
LORA_TL_TABLES = {
    "Original": [
        {
            "Arsitektur": "VGG16",
            "Layer LoRA": 3,
            "Parameter LoRA": 122880,
            "Parameter Dilatih": 256515,
            "Persentase dari Total": "1,71%",
            "Optimizer": "AdamW (LoRA)",
            "Best Epoch": 26,
            "Train Acc": 0.9850,
            "Accuracy": 0.7624,
            "Precision (macro)": 0.7627,
            "Recall (macro)": 0.7623,
            "F1 (macro)": 0.7581,
            "Waktu (s)": 4429.40,
        },
    ],
    "Flip": [
        {
            "Arsitektur": "VGG16",
            "Layer LoRA": 3,
            "Parameter LoRA": 122880,
            "Parameter Dilatih": 256515,
            "Persentase dari Total": "1,71%",
            "Optimizer": "AdamW (LoRA)",
            "Best Epoch": 12,
            "Train Acc": 0.8600,
            "Accuracy": 0.7129,
            "Precision (macro)": 0.7216,
            "Recall (macro)": 0.7115,
            "F1 (macro)": 0.7120,
            "Waktu (s)": 2815.25,
        },
    ],
    "Rotate": [
        {
            "Arsitektur": "VGG16",
            "Layer LoRA": 3,
            "Parameter LoRA": 122880,
            "Parameter Dilatih": 256515,
            "Persentase dari Total": "1,71%",
            "Optimizer": "AdamW (LoRA)",
            "Best Epoch": 20,
            "Train Acc": 0.9625,
            "Accuracy": 0.7426,
            "Precision (macro)": 0.7524,
            "Recall (macro)": 0.7424,
            "F1 (macro)": 0.7371,
            "Waktu (s)": 3846.40,
        },
    ],
}

# Parameter adapter LoRA per arsitektur Transfer Learning (tabel parameter dokumen eksperimen).
LORA_ADAPTER_PARAMS = [
    {"Arsitektur": "ResNet50", "Layer LoRA": 10, "Parameter LoRA": 262144, "Parameter Dilatih": 795139, "Persentase dari Total": "3,26%"},
    {"Arsitektur": "VGG16", "Layer LoRA": 3, "Parameter LoRA": 122880, "Parameter Dilatih": 256515, "Persentase dari Total": "1,71%"},
    {"Arsitektur": "MobileNetV2", "Layer LoRA": 3, "Parameter LoRA": 32000, "Parameter Dilatih": 365315, "Persentase dari Total": "13,93%"},
]

# Akurasi TL standard pada dokumen eksperimen (basis pembanding delta LoRA).
# Catatan: angka ini berasal dari run TL dokumen (2), BUKAN tabel TL legacy dashboard.
LORA_TL_STANDARD_ACC = {
    "Original": {"ResNet50": 0.7327, "VGG16": 0.7327, "MobileNetV2": 0.6931},
    "Flip": {"ResNet50": 0.7129, "VGG16": 0.7327, "MobileNetV2": 0.6832},
    "Rotate": {"ResNet50": 0.7030, "VGG16": 0.7327, "MobileNetV2": 0.6733},
}

# Selisih akurasi TL + LoRA terhadap TL standard (poin persen) per arsitektur & dataset.
LORA_TL_DELTA = {
    "Original": {"ResNet50": 0.00, "VGG16": 2.97, "MobileNetV2": 3.96},
    "Flip": {"ResNet50": 0.99, "VGG16": -1.98, "MobileNetV2": 2.97},
    "Rotate": {"ResNet50": -1.98, "VGG16": 0.99, "MobileNetV2": 2.97},
}

# Metrik per kelas LoRA yang tersedia di dokumen eksperimen (TP/FP/FN/TN, Support).
LORA_PER_CLASS = {
    "CNN+LoRA": {
        "Original": {
            "model": "CNN Config 5 + LoRA",
            "accuracy": 0.6931,
            "rows": [
                {"Kelas": "Cukup Layak", "TP": 20, "FP": 10, "FN": 13, "TN": 58, "Precision": 0.6667, "Recall": 0.6061, "Specificity": 0.8529, "F1-Score": 0.6349, "Support": 33},
                {"Kelas": "Layak", "TP": 27, "FP": 7, "FN": 7, "TN": 60, "Precision": 0.7941, "Recall": 0.7941, "Specificity": 0.8955, "F1-Score": 0.7941, "Support": 34},
                {"Kelas": "Tidak Layak", "TP": 23, "FP": 14, "FN": 11, "TN": 53, "Precision": 0.6216, "Recall": 0.6765, "Specificity": 0.7910, "F1-Score": 0.6479, "Support": 34},
            ],
            "macro": {"Precision": 0.6941, "Recall": 0.6922, "Specificity": 0.8465, "F1-Score": 0.6923},
        },
        "Flip": {
            "model": "CNN Config 3 + LoRA",
            "accuracy": 0.7228,
            "rows": [
                {"Kelas": "Cukup Layak", "TP": 23, "FP": 9, "FN": 10, "TN": 59, "Precision": 0.7188, "Recall": 0.6970, "Specificity": 0.8676, "F1-Score": 0.7077, "Support": 33},
                {"Kelas": "Layak", "TP": 26, "FP": 9, "FN": 8, "TN": 58, "Precision": 0.7429, "Recall": 0.7647, "Specificity": 0.8657, "F1-Score": 0.7536, "Support": 34},
                {"Kelas": "Tidak Layak", "TP": 24, "FP": 10, "FN": 10, "TN": 57, "Precision": 0.7059, "Recall": 0.7059, "Specificity": 0.8507, "F1-Score": 0.7059, "Support": 34},
            ],
            "macro": {"Precision": 0.7225, "Recall": 0.7225, "Specificity": 0.8613, "F1-Score": 0.7224},
        },
    },
    "TL+LoRA": {
        "Original": {
            "model": "VGG16 + LoRA",
            "accuracy": 0.7624,
            "rows": [
                {"Kelas": "Cukup Layak", "TP": 25, "FP": 11, "FN": 8, "TN": 57, "Precision": 0.6944, "Recall": 0.7576, "Specificity": 0.8382, "F1-Score": 0.7246, "Support": 33},
                {"Kelas": "Layak", "TP": 31, "FP": 7, "FN": 3, "TN": 60, "Precision": 0.8158, "Recall": 0.9118, "Specificity": 0.8955, "F1-Score": 0.8611, "Support": 34},
                {"Kelas": "Tidak Layak", "TP": 21, "FP": 6, "FN": 13, "TN": 61, "Precision": 0.7778, "Recall": 0.6176, "Specificity": 0.9104, "F1-Score": 0.6885, "Support": 34},
            ],
            "macro": {"Precision": 0.7627, "Recall": 0.7623, "Specificity": 0.8814, "F1-Score": 0.7581},
        },
    },
}

LORA_PROVENANCE = {
    "sumber": "255,259,265_Machine Learning 7D (2).docx — Bab LoRA (CNN+LoRA & TL+LoRA)",
    "protokol_split": "Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji; 101 citra uji Original dipakai lintas skema.",
    "status": "legacy",
    "catatan": (
        "Eksperimen LoRA dijalankan di atas model terbaik tiap skema. Selisih TL+LoRA pada tabel delta "
        "dibandingkan terhadap run TL standard dokumen eksperimen (VGG16 73,27%), bukan tabel TL legacy dashboard. "
        "Confusion matrix lengkap LoRA tidak tersedia; hanya metrik per kelas pada dataset tertentu."
    ),
}

# Confusion Matrix eksak (urutan baris/kolom: Cukup Layak, Layak, Tidak Layak)
CONFUSION_MATRICES = {
    "Klasik (SVM)": {
        "Original": {"model": "Canny + SVM OvR", "matrix": [[22, 3, 8], [3, 27, 4], [9, 4, 21]]},
        "Flip": {"model": "Sobel + SVM OvO", "matrix": [[21, 5, 7], [8, 22, 4], [19, 6, 9]]},
        "Rotate": {"model": "Sobel + SVM OvO", "matrix": [[18, 4, 11], [5, 28, 1], [7, 5, 22]]},
    },
    "Deep Learning (CNN)": {
        "Original": {"model": "Config 4 (SGD Nesterov - BS 32)", "matrix": [[28, 2, 3], [4, 28, 2], [8, 5, 21]]},
        "Flip": {"model": "Config 4 (SGD Nesterov - BS 32)", "matrix": [[18, 5, 10], [2, 29, 3], [5, 5, 24]]},
        "Rotate": {"model": "Config 4 (SGD Nesterov - BS 32)", "matrix": [[26, 0, 7], [4, 27, 3], [6, 5, 23]]},
    },
    "Transfer Learning": {
        "Original": {"model": "ResNet50 (RMSprop)", "matrix": [[26, 3, 4], [4, 29, 1], [14, 3, 17]]},
        "Flip": {"model": "VGG16 (Adam)", "matrix": [[22, 3, 8], [3, 30, 1], [8, 5, 21]]},
        "Rotate": {"model": "ResNet50 (RMSprop)", "matrix": [[25, 2, 6], [2, 29, 3], [9, 4, 21]]},
    },
}

# Rekapitulasi lintas 3 pendekatan untuk benchmarking antar skema dataset
BENCHMARK_SUMMARY = [
    {"Pendekatan": "Klasik (SVM)", "Dataset": "Original", "Model Terbaik": "Canny + SVM OvR", "Parameter": 1783, "Accuracy": 0.6931, "Precision (macro)": 0.6925, "Recall (macro)": 0.6928, "F1 (macro)": 0.6926, "Waktu (s)": 10.83},
    {"Pendekatan": "Klasik (SVM)", "Dataset": "Flip", "Model Terbaik": "Sobel + SVM OvO", "Parameter": 1783, "Accuracy": 0.5149, "Precision (macro)": 0.5181, "Recall (macro)": 0.5160, "F1 (macro)": 0.5029, "Waktu (s)": 11.65},
    {"Pendekatan": "Klasik (SVM)", "Dataset": "Rotate", "Model Terbaik": "Sobel + SVM OvO", "Parameter": 1783, "Accuracy": 0.6733, "Precision (macro)": 0.6679, "Recall (macro)": 0.6720, "F1 (macro)": 0.6691, "Waktu (s)": 11.13},
    {"Pendekatan": "Deep Learning (CNN)", "Dataset": "Original", "Model Terbaik": "CNN Config 4 (SGD Nesterov)", "Parameter": 1143299, "Accuracy": 0.7624, "Precision (macro)": 0.7692, "Recall (macro)": 0.7632, "F1 (macro)": 0.7596, "Waktu (s)": 21.10},
    {"Pendekatan": "Deep Learning (CNN)", "Dataset": "Flip", "Model Terbaik": "CNN Config 4 (SGD Nesterov)", "Parameter": 1143299, "Accuracy": 0.7030, "Precision (macro)": 0.7041, "Recall (macro)": 0.7014, "F1 (macro)": 0.6971, "Waktu (s)": 15.69},
    {"Pendekatan": "Deep Learning (CNN)", "Dataset": "Rotate", "Model Terbaik": "CNN Config 4 (SGD Nesterov)", "Parameter": 1143299, "Accuracy": 0.7525, "Precision (macro)": 0.7543, "Recall (macro)": 0.7528, "F1 (macro)": 0.7528, "Waktu (s)": 17.47},
    {"Pendekatan": "Transfer Learning", "Dataset": "Original", "Model Terbaik": "ResNet50 (RMSprop)", "Parameter": 24120707, "Accuracy": 0.7129, "Precision (macro)": 0.7307, "Recall (macro)": 0.7136, "F1 (macro)": 0.7077, "Waktu (s)": 64.30},
    {"Pendekatan": "Transfer Learning", "Dataset": "Flip", "Model Terbaik": "VGG16 (Adam)", "Parameter": 14848323, "Accuracy": 0.7228, "Precision (macro)": 0.7187, "Recall (macro)": 0.7222, "F1 (macro)": 0.7188, "Waktu (s)": 101.91},
    {"Pendekatan": "Transfer Learning", "Dataset": "Rotate", "Model Terbaik": "ResNet50 (RMSprop)", "Parameter": 24120707, "Accuracy": 0.7426, "Precision (macro)": 0.7410, "Recall (macro)": 0.7427, "F1 (macro)": 0.7405, "Waktu (s)": 47.58},
    # Pendekatan IV: LoRA — satu baris per dataset berisi model LoRA terbaiknya.
    # Parameter = total parameter basis model sebelum adapter (agar sebanding dengan baris lain).
    {"Pendekatan": "LoRA", "Dataset": "Original", "Model Terbaik": "VGG16 + LoRA (r=8)", "Parameter": 14848323, "Accuracy": 0.7624, "Precision (macro)": 0.7627, "Recall (macro)": 0.7623, "F1 (macro)": 0.7581, "Waktu (s)": 4429.40},
    {"Pendekatan": "LoRA", "Dataset": "Flip", "Model Terbaik": "CNN Config 3 + LoRA", "Parameter": 1218212, "Accuracy": 0.7228, "Precision (macro)": 0.7225, "Recall (macro)": 0.7225, "F1 (macro)": 0.7224, "Waktu (s)": 122.14},
    {"Pendekatan": "LoRA", "Dataset": "Rotate", "Model Terbaik": "VGG16 + LoRA (r=8)", "Parameter": 14848323, "Accuracy": 0.7426, "Precision (macro)": 0.7524, "Recall (macro)": 0.7424, "F1 (macro)": 0.7371, "Waktu (s)": 3846.40},
]


# ------------------------------------------------------------------------------
# Katalog Live Testing — 2 varian model per pendekatan (total 8 varian)
# ------------------------------------------------------------------------------

LIVE_TEST_CATALOG = {
    "Klasik (SVM)": [
        {
            "variant_id": "klasik_canny_ovr_original",
            "approach": "Klasik (SVM)",
            "label": "Canny + OvR Original",
            "full_label": "Klasik · Canny + OvR Original",
            "dataset": "Original",
            "accuracy": 0.6931,
            "artifact": "svm_best.joblib",
            "kind": "svm",
            "filter": "canny",
            "strategy": "ovr",
            "role": "utama",
            "note": "SVM Canny + One-vs-Rest, akurasi uji tertinggi pendekatan Klasik (69,31%).",
        },
        {
            "variant_id": "klasik_canny_ovo_original",
            "approach": "Klasik (SVM)",
            "label": "Canny + OvO Original",
            "full_label": "Klasik · Canny + OvO Original",
            "dataset": "Original",
            "accuracy": 0.6832,
            "artifact": "svm_alt.joblib",
            "kind": "svm",
            "filter": "canny",
            "strategy": "ovo",
            "role": "pembanding",
            "note": "SVM Canny + One-vs-One sebagai pembanding strategi OvR (68,32%).",
        },
    ],
    "Deep Learning (CNN)": [
        {
            "variant_id": "cnn_config4_original",
            "approach": "Deep Learning (CNN)",
            "label": "CNN Config 4 Original",
            "full_label": "CNN · Config 4 Original",
            "dataset": "Original",
            "accuracy": 0.7624,
            "artifact": "cnn_best.keras",
            "norm_stats": "cnn_norm_stats.npz",
            "kind": "cnn",
            "input_size": IMG_SIZE_CNN,
            "role": "utama",
            "note": "Custom CNN Config 4 (SGD Nesterov, BS 32), akurasi uji tertinggi pendekatan Deep Learning (76,24%).",
        },
        {
            "variant_id": "cnn_config3_original",
            "approach": "Deep Learning (CNN)",
            "label": "CNN Config 3 Original",
            "full_label": "CNN · Config 3 Original",
            "dataset": "Original",
            "accuracy": 0.7327,
            "artifact": "cnn_alt.keras",
            "norm_stats": "cnn_alt_norm_stats.npz",
            "kind": "cnn",
            "input_size": IMG_SIZE_CNN,
            "role": "pembanding",
            "note": "Custom CNN Config 3 (AdamW - Regularized) sebagai pembanding konfigurasi (73,27%).",
        },
    ],
    "Transfer Learning": [
        {
            "variant_id": "tl_resnet50_rotate",
            "approach": "Transfer Learning",
            "label": "ResNet50 Rotate",
            "full_label": "TL · ResNet50 Rotate",
            "dataset": "Rotate",
            "accuracy": 0.7426,
            "artifact": "tl_best.keras",
            "kind": "tl",
            "arch": "resnet50",
            "input_size": IMG_SIZE_TL,
            "role": "utama",
            "note": "Transfer Learning ResNet50 (RMSprop) pada skema Rotate, akurasi uji tertinggi TL (74,26%).",
        },
        {
            "variant_id": "tl_vgg16_rotate",
            "approach": "Transfer Learning",
            "label": "VGG16 Rotate",
            "full_label": "TL · VGG16 Rotate",
            "dataset": "Rotate",
            "accuracy": 0.7327,
            "artifact": "tl_alt.keras",
            "kind": "tl",
            "arch": "vgg16",
            "input_size": IMG_SIZE_TL,
            "role": "pembanding",
            "note": "Transfer Learning VGG16 (Adam) pada skema Rotate sebagai pembanding arsitektur (73,27%).",
        },
    ],
    "LoRA": [
        {
            "variant_id": "lora_vgg16_original",
            "approach": "LoRA",
            "label": "VGG16+LoRA Original",
            "full_label": "LoRA · VGG16+LoRA Original",
            "dataset": "Original",
            "accuracy": 0.7624,
            "artifact": "tl_lora_best.keras",
            "kind": "tl_lora",
            "arch": "vgg16",
            "input_size": IMG_SIZE_TL,
            "role": "utama",
            "note": "VGG16 + LoRA (r=8, alpha=16) Original, akurasi uji tertinggi pendekatan LoRA (76,24%).",
        },
        {
            "variant_id": "lora_cnn_config3_flip",
            "approach": "LoRA",
            "label": "CNN Config 3+LoRA Flip",
            "full_label": "LoRA · CNN Config 3+LoRA Flip",
            "dataset": "Flip",
            "accuracy": 0.7228,
            "artifact": "cnn_lora_best.keras",
            "norm_stats": "cnn_lora_norm_stats.npz",
            "kind": "cnn_lora",
            "input_size": IMG_SIZE_CNN,
            "role": "pembanding",
            "note": "CNN Config 3 + LoRA (r=8, alpha=16) Flip sebagai pembanding pada dataset Flip (72,28%).",
        },
    ],
}

LIVE_TEST_VARIANTS = [v for rows in LIVE_TEST_CATALOG.values() for v in rows]


def get_live_variant(variant_id):
    """Ambil metadata satu varian Live Testing berdasarkan variant_id (None bila tidak ada)."""
    for v in LIVE_TEST_VARIANTS:
        if v["variant_id"] == variant_id:
            return v
    return None


def get_live_variants(approach=None):
    """Ambil daftar varian Live Testing untuk satu pendekatan (atau seluruhnya bila approach=None)."""
    if approach is None:
        return list(LIVE_TEST_VARIANTS)
    return list(LIVE_TEST_CATALOG.get(approach, []))


def compute_per_class_metrics(cm_matrix, labels=None):
    """Hitung TP, FP, FN, TN, Precision, Recall, Specificity, dan F1-Score dari confusion matrix 3x3."""
    if labels is None:
        labels = CM_LABELS
    total = sum(sum(row) for row in cm_matrix)
    rows = []
    for i, cls_name in enumerate(labels):
        tp = cm_matrix[i][i]
        fp = sum(cm_matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(cm_matrix[i]) - tp
        tn = total - tp - fp - fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({
            "Kelas": cls_name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Specificity": round(spec, 4),
            "F1-Score": round(f1, 4),
        })
    return pd.DataFrame(rows)


def compute_error_pairs(cm_matrix, labels=None):
    """Ekstrak pasangan misklasifikasi (Aktual -> Prediksi) terurut dari jumlah kesalahan tertinggi."""
    if labels is None:
        labels = CM_LABELS
    pairs = []
    for i, actual in enumerate(labels):
        for j, pred in enumerate(labels):
            if i != j and cm_matrix[i][j] > 0:
                if (actual == "Layak" and pred == "Tidak Layak") or (actual == "Tidak Layak" and pred == "Layak"):
                    severity = "Tinggi (Selisih 2 Tingkat)"
                else:
                    severity = "Sedang (Kelas Berdekatan)"
                pairs.append({
                    "Pasangan Kesalahan": f"{actual} -> {pred}",
                    "Aktual": actual,
                    "Prediksi": pred,
                    "Jumlah": cm_matrix[i][j],
                    "Tingkat Risiko": severity,
                })
    return pd.DataFrame(pairs).sort_values("Jumlah", ascending=False).reset_index(drop=True)


def get_benchmark_df():
    """Kembalikan DataFrame perbandingan seluruh pendekatan dan skema dataset."""
    return pd.DataFrame(BENCHMARK_SUMMARY)
