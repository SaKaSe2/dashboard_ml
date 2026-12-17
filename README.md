---
title: Shuttlecock QC Dashboard
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Shuttlecock QC Dashboard

Dashboard Streamlit untuk klasifikasi tingkat kelayakan fisik shuttlecock bulutangkis (Layak, Cukup Layak, Tidak Layak) menggunakan tiga pendekatan pemodelan:

- **Klasik (SVM):** Canny/Sobel + HOG + Histogram + PCA + SVM RBF.
- **Deep Learning:** Custom CNN Config 4 (SGD Nesterov).
- **Transfer Learning:** ResNet50 (Dual-Pooling Head), VGG16, dan MobileNetV2.

## Fitur Utama

1. Ringkasan proyek, eksplorasi dataset (EDA), dan sinkronisasi 3 versi dataset (Original, Flip, Rotate) dari Google Drive.
2. Perbandingan performa lintas pendekatan dan skema augmentasi.
3. Evaluasi detail per pendekatan (confusion matrix, metrik per kelas, 5-fold CV, PCA 2D, dan learning curves).
4. Live testing 4 mode input (Upload Tunggal, Upload Batch, Kamera, Sampel Data Uji) dengan visualisasi preprocessing, Grad-CAM / Activation Map, dan disk cache.
5. Uji & Ulasan prediksi (human-in-the-loop audit) dengan statistik kesesuaian, confusion matrix lapangan, dan export CSV.
6. Analisis pola kesalahan dan simulasi ambang keyakinan quality control.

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
