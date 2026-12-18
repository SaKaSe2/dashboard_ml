---
title: Shuttlecock QC Dashboard
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Shuttlecock QC Dashboard

Dashboard Streamlit untuk klasifikasi tingkat kelayakan fisik shuttlecock bulutangkis (Layak, Cukup Layak, Tidak Layak) menggunakan empat pendekatan pemodelan:

- **Klasik (SVM):** Canny/Sobel + HOG + Histogram + PCA + SVM RBF.
- **Deep Learning:** Custom CNN Config 4 (SGD Nesterov).
- **Transfer Learning:** ResNet50 (Dual-Pooling Head), VGG16, dan MobileNetV2.
- **LoRA (Low-Rank Adaptation):** Adapter LoRA (r=8, alpha=16) pada Custom CNN dan Transfer Learning backbone.

## Fitur Utama

1. Ringkasan proyek, eksplorasi dataset (EDA), dan sinkronisasi 3 versi dataset (Original, Flip, Rotate) dari Google Drive.
2. Perbandingan performa lintas pendekatan dan skema augmentasi.
3. Evaluasi detail per pendekatan (confusion matrix, metrik per kelas, 5-fold CV, PCA 2D, learning curves, dan tab LoRA).
4. Live testing 4 mode input (Upload Tunggal, Upload Batch, Kamera, Sampel Data Uji) yang membandingkan **2 model per pendekatan** (total 8 varian) dengan visualisasi preprocessing, Grad-CAM / Activation Map, dan disk cache.
5. Uji & Ulasan prediksi (human-in-the-loop audit) dengan statistik kesesuaian, confusion matrix lapangan, dan export CSV.
6. Analisis pola kesalahan dan simulasi ambang keyakinan quality control.
7. **Pendekatan keempat (LoRA):** tabel delta akurasi TL+LoRA vs TL standard, metrik per kelas CNN+LoRA, parameter adapter per arsitektur.

## Arsip Eksperimen (`Model/`)

Seluruh dokumentasi, notebook bersih, tabel `metrik.csv`, confusion matrix, dan grafik evaluasi tiap eksperimen tersusun di folder [`Model/`](Model/README.md):
- `Model/klasik/`, `Model/deep_learning/`, `Model/transfer_learning/` — notebook bersih + folder `eksperimen/{original,flip,rotate}/`.
- `Model/lora/` — folder `eksperimen/cnn_lora/` dan `eksperimen/tl_lora/` per skema dataset.
- `Model/live_testing/` — peta 8 varian live testing + notebook Colab [`Train_Live_Testing_Models_Colab.ipynb`](Model/live_testing/Train_Live_Testing_Models_Colab.ipynb) untuk melatih 5 artefak tambahan.

## Menjalankan Lokal

```powershell
pip install -r requirements.txt
streamlit run app.py
```

- Aplikasi terbuka di `http://localhost:8501`.
- Model diunduh dari folder Google Drive publik; klik **Sinkronkan Model Drive** di halaman *Live Testing* atau set `SHUTTLECOCK_AUTO_SYNC_MODELS=1`.
- Dataset 501 citra disinkronkan lewat panel **Sinkronkan atau Tambah Dataset** di halaman *Ringkasan & Dataset*.

## Catatan Deploy di Hugging Face Spaces

- Artefak model otomatis diunduh dari folder Google Drive publik pada saat aplikasi pertama kali diakses.
- Untuk mengaktifkan fitur Galeri Augmentasi dan Sampel Data Uji (101 citra), gunakan panel **Sinkronkan atau Tambah Dataset** pada halaman pertama.

## Metodologi Evaluasi & Konsistensi Angka

- **Split berlapis:** 501 citra Original → 400 latih / 101 uji (stratified, SEED 42).
- **Validation internal:** 400 data latih dipecah lagi menjadi 320 latih / 80 validasi (`VAL_RATIO` di
  `metrics_data.py`). `EarlyStopping` dan `ReduceLROnPlateau` hanya memantau validation set ini;
  101 data uji dipakai sekali untuk evaluasi akhir agar tidak ada kebocoran data.
- **Status angka saat ini:** `METRICS_PROVENANCE` di `metrics_data.py` menandai status `legacy`, artinya
  tabel masih berasal dari run sebelum validation set dipisahkan. Setelah pelatihan dijalankan ulang
  (notebook Colab, `FORCE_RETRAIN = True`), perbarui tabel di `metrics_data.py` dan ubah status menjadi
  `final`.
- **Cek konsistensi:** jalankan `python tools/check_metrics.py` dari folder `Dashboard`. Skrip ini
  menghitung ulang akurasi serta metrik makro dari setiap confusion matrix dan membandingkannya dengan
  tabel benchmark, sehingga salah ketik atau angka usang langsung terdeteksi (exit code 1).
- Stat card dan narasi di halaman Perbandingan Model kini dihitung dari `BENCHMARK_SUMMARY`, bukan
  ditulis manual.
- **Pendekatan keempat LoRA** berasal dari `255,259,265_Machine Learning 7D (2).docx` dengan provenance tersendiri;
  delta TL + LoRA dihitung terhadap TL standard dokumen eksperimen LoRA, bukan tabel TL legacy dashboard.
- Struktur `Dashboard/Model/` berisi arsip eksperimen per pendekatan (README, metrik CSV, gambar, notebook bersih);
  file model biner (`*.joblib`, `*.keras`, `*.npz`) berada di Drive/`saved_models/` (gitignored) dan hanya namanya dicantumkan.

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

## Struktur Folder

```text
Dashboard/
├── app.py              (modul Streamlit runtime)
├── metrics_data.py     (sumber seluruh angka evaluasi)
├── utils_inference.py  (loader/inferensi 8 varian + Grad-CAM)
├── Model/              (arsip eksperimen, hanya baca/documentation)
│   ├── README.md
│   ├── klasik/...
│   ├── deep_learning/...
│   ├── transfer_learning/...
│   ├── lora/...
│   └── live_testing/...
├── saved_models/       (gitignored, file model biner dari Drive)
└── requirements.txt
```

## Menjalankan Lokal

```powershell
pip install -r requirements.txt
streamlit run app.py
```

- Aplikasi terbuka di `http://localhost:8501`.
- Model diunduh dari folder Google Drive publik; klik **Sinkronkan Model Drive** di halaman *Live Testing* atau set `SHUTTLECOCK_AUTO_SYNC_MODELS=1`.
- Dataset 501 citra disinkronkan lewat panel **Sinkronkan atau Tambah Dataset** di halaman *Ringkasan & Dataset*.
