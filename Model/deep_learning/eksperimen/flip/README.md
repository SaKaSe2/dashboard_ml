# Deep Learning (CNN) — Skema Flip

## Tujuan
Membandingkan lima konfigurasi hyperparameter Custom CNN (arsitektur 3 blok konvolusi
32→64→128 filter, MaxPooling, Dropout, Flatten, Dense 128, Dropout, Dense softmax 3 kelas;
regularisasi L2 1e-4) pada tensor 3-kanal berukuran 64×64×3
(`[Grayscale+CLAHE, Sobel, Canny]`, normalisasi Z-score per channel dari data latih).
Yang divariasikan: optimizer (Adam, RMSprop, AdamW, SGD Nesterov momentum 0.9),
learning rate, batch size, dan dropout.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Flip**: Data latih 400 citra Flip (augmentasi pencerminan horizontal); diuji pada 101 citra uji Original.
- Statistik normalisasi (mean/std per channel) dihitung dari data latih.
- Callback: `EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True)`
  dan `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5)`.

## Konfigurasi Varian & Metrik
| Konfigurasi | Optimizer | Learning Rate | Batch Size | Dropout | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config 4 (SGD Nesterov - BS 32) | SGD | 0,0080 | 32 | 0,3500 | 17 | 0,8125 | 0,7030 | 0,7041 | 0,7014 | 0,6971 | 15,6900 |
| Config 2 (RMSprop - LR 8e-4) | RMSprop | 0,0008 | 16 | 0,3500 | 25 | 0,9900 | 0,6931 | 0,7002 | 0,6919 | 0,6894 | 23,5400 |
| Config 5 (SGD Nesterov - BS 16) | SGD | 0,0050 | 16 | 0,4000 | 30 | 0,8350 | 0,6931 | 0,6998 | 0,6916 | 0,6885 | 25,5300 |
| Config 3 (AdamW - Regularized) | AdamW | 0,0010 | 16 | 0,4000 | 14 | 0,8500 | 0,6733 | 0,6712 | 0,6717 | 0,6684 | 16,9100 |
| Config 1 (Baseline - Adam) | Adam | 0,0010 | 32 | 0,4000 | 23 | 0,8475 | 0,6733 | 0,6787 | 0,6717 | 0,6682 | 17,2800 |

Model terbaik pada skema ini: **Config 4 (SGD Nesterov - BS 32)** dengan Accuracy
**0,7030**, F1-macro **0,6971**, waktu 15,69 detik.

### Metrik Per Kelas — Config 4 (SGD Nesterov - BS 32)
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 18 | 7 | 15 | 61 | 0,7200 | 0,5455 | 0,8971 | 0,6207 |
| Layak | 29 | 10 | 5 | 57 | 0,7436 | 0,8529 | 0,8507 | 0,7945 |
| Tidak Layak | 24 | 13 | 10 | 54 | 0,6486 | 0,7059 | 0,8060 | 0,6761 |

### Confusion Matrix 3×3 — Config 4 (SGD Nesterov - BS 32)
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 18 | 5 | 10 |
| Aktual: Layak | 2 | 29 | 3 |
| Aktual: Tidak Layak | 5 | 5 | 24 |

## Provenance
- Sumber angka: 255,259,265_Machine_Learning_7D (1).ipynb - Bab II (salinan bersih: `../../kode/notebook_eksperimen.ipynb`).
- Status protokol: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.

## Artefak Live Testing Terkait
| Varian Live Testing | Artefak | Keterangan |
| --- | --- | --- |
| CNN · Config 4 Original | `cnn_best.keras` + `cnn_norm_stats.npz` | Artefak legacy di Drive/`saved_models/` |
| CNN · Config 3 Original | `cnn_alt.keras` + `cnn_alt_norm_stats.npz` | Dilatih notebook `Model/live_testing` (belum ada di Drive sampai notebook dijalankan) |

Model terbaik Flip/Rotate (Config 4) tidak disertakan sebagai varian Live Testing.

## Berkas
- [`metrik.csv`](metrik.csv), [`metrik_per_kelas.csv`](metrik_per_kelas.csv), [`confusion_matrix.csv`](confusion_matrix.csv)
- [`gambar/`](gambar/) — kurva pelatihan, grafik metrik, grid & detail confusion matrix skema Flip
