# `Dashboard/Model/` — Arsip Eksperimen & Notebook Pelatihan

Folder ini **bukan** tempat modul runtime dashboard. Modul Streamlit tetap berada di root
`Dashboard/` (`app.py`, `metrics_data.py`, `utils_inference.py`). Folder `Model/` menyimpan arsip
eksperimen per pendekatan agar angka pada dashboard dapat ditelusuri sampai ke data mentahnya.

## Struktur Folder
```
Dashboard/Model/
├── README.md                       (file ini)
├── klasik/
│   ├── README.md
│   ├── kode/notebook_eksperimen.ipynb
│   ├── gambar/
│   └── eksperimen/{original,flip,rotate}/  (README.md, metrik.csv, metrik_per_kelas.csv, confusion_matrix.csv, gambar/)
├── deep_learning/
│   ├── README.md
│   ├── kode/notebook_eksperimen.ipynb
│   ├── gambar/
│   └── eksperimen/{original,flip,rotate}/
├── transfer_learning/
│   ├── README.md
│   ├── kode/notebook_eksperimen.ipynb
│   ├── gambar/
│   └── eksperimen/{original,flip,rotate}/
├── lora/
│   ├── README.md
│   └── eksperimen/
│       ├── cnn_lora/{original,flip,rotate}/
│       └── tl_lora/{original,flip,rotate}/
└── live_testing/
    ├── README.md
    └── Train_Live_Testing_Models_Colab.ipynb
```

## Prinsip Data
1. **Satu sumber angka:** seluruh angka dashboard bersumber dari `Dashboard/metrics_data.py`.
   CSV/README di folder ini dihasilkan dari modul tersebut dan divalidasi ulang oleh
   `python tools/check_metrics.py` (dijalankan dari folder `Dashboard/`).
2. **Tiga pendekatan awal (Klasik, CNN, TL)** memakai angka yang sudah tervalidasi di dashboard dan
   berstatus provenance **legacy** sampai pelatihan ulang protokol `VAL_RATIO` dijalankan.
   Angka tersebut **tidak diubah** oleh penambahan LoRA.
3. **Pendekatan keempat LoRA** berasal dari `255,259,265_Machine Learning 7D (2).docx` dengan
   provenance tersendiri (`LORA_PROVENANCE`). Delta TL + LoRA dihitung terhadap TL standard dokumen
   eksperimen LoRA, bukan tabel TL legacy dashboard.
4. **Notebook bersih** di `kode/notebook_eksperimen.ipynb` adalah salinan tanpa output sel dari
   notebook sumber (`255,259,265_Machine_Learning_7D (1).ipynb` di folder Downloads untuk
   Klasik & CNN, `Machine_Learning_7D_Transfer_Learning.ipynb` di root proyek untuk TL). Notebook sumber tidak diubah.
5. **Model biner tidak di-commit.** File `*.joblib`, `*.keras`, `*.npz`, dan `*.json` hasil pelatihan
   berada di Google Drive (`https://drive.google.com/drive/folders/1Wyah2ugGKDyeGPM21rt1wQKdQctmua5Y?usp=drive_link`) dan disinkronkan ke `Dashboard/saved_models/`
   (gitignored). Arsip ini hanya mencantumkan nama artefaknya.

## Artefak Model di Drive / `saved_models/`
| Artefak | Varian Live Testing | Status |
| --- | --- | --- |
| `svm_best.joblib` | Klasik · Canny + OvR Original | Legacy (sudah ada di Drive) |
| `svm_alt.joblib` | Klasik · Canny + OvO Original | Baru — dilatih notebook `live_testing` |
| `cnn_best.keras` + `cnn_norm_stats.npz` | CNN · Config 4 Original | Legacy (sudah ada di Drive) |
| `cnn_alt.keras` + `cnn_alt_norm_stats.npz` | CNN · Config 3 Original | Baru — dilatih notebook `live_testing` |
| `tl_best.keras` | TL · ResNet50 Rotate | Legacy (sudah ada di Drive) |
| `tl_alt.keras` | TL · VGG16 Rotate | Baru — dilatih notebook `live_testing` |
| `tl_lora_best.keras` | LoRA · VGG16+LoRA Original | Baru — dilatih notebook `live_testing` |
| `cnn_lora_best.keras` + `cnn_lora_norm_stats.npz` | LoRA · CNN Config 3+LoRA Flip | Baru — dilatih notebook `live_testing` |
| `live_models_meta.json` | Ringkasan hasil pelatihan 5 artefak baru | Baru — dihasilkan notebook `live_testing` |
| `training_histories.json`, `pca_2d_coords.npz`, `test_predictions_cache.json` | Pendukung halaman Evaluasi Detail & Analisis QC | Legacy (sudah ada di Drive) |

## Validasi
```powershell
cd Dashboard
python tools/check_metrics.py
```
Validator memeriksa konsistensi `metrics_data.py` (termasuk LoRA) serta kecocokan CSV dan README
di folder `Model/` terhadap sumber angkanya.
