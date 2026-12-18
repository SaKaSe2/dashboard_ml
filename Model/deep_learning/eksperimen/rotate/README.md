# Deep Learning (CNN) — Skema Rotate

## Tujuan
Membandingkan lima konfigurasi hyperparameter Custom CNN (arsitektur 3 blok konvolusi
32→64→128 filter, MaxPooling, Dropout, Flatten, Dense 128, Dropout, Dense softmax 3 kelas;
regularisasi L2 1e-4) pada tensor 3-kanal berukuran 64×64×3
(`[Grayscale+CLAHE, Sobel, Canny]`, normalisasi Z-score per channel dari data latih).
Yang divariasikan: optimizer (Adam, RMSprop, AdamW, SGD Nesterov momentum 0.9),
learning rate, batch size, dan dropout.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Rotate**: Data latih 400 citra Rotate (augmentasi rotasi sudut kecil ±10°–15°); diuji pada 101 citra uji Original.
- Statistik normalisasi (mean/std per channel) dihitung dari data latih.
- Callback: `EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True)`
  dan `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5)`.

## Konfigurasi Varian & Metrik
| Konfigurasi | Optimizer | Learning Rate | Batch Size | Dropout | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config 4 (SGD Nesterov - BS 32) | SGD | 0,0080 | 32 | 0,3500 | 25 | 0,9100 | 0,7525 | 0,7543 | 0,7528 | 0,7528 | 17,4700 |
| Config 5 (SGD Nesterov - BS 16) | SGD | 0,0050 | 16 | 0,4000 | 24 | 0,9200 | 0,7327 | 0,7323 | 0,7326 | 0,7324 | 19,0700 |
| Config 2 (RMSprop - LR 8e-4) | RMSprop | 0,0008 | 16 | 0,3500 | 16 | 0,9325 | 0,7129 | 0,7115 | 0,7124 | 0,7116 | 16,7200 |
| Config 1 (Baseline - Adam) | Adam | 0,0010 | 32 | 0,4000 | 15 | 0,8075 | 0,6931 | 0,6916 | 0,6925 | 0,6919 | 14,4700 |
| Config 3 (AdamW - Regularized) | AdamW | 0,0010 | 16 | 0,4000 | 10 | 0,7800 | 0,6832 | 0,6864 | 0,6824 | 0,6837 | 14,4800 |

Model terbaik pada skema ini: **Config 4 (SGD Nesterov - BS 32)** dengan Accuracy
**0,7525**, F1-macro **0,7528**, waktu 17,47 detik.

### Metrik Per Kelas — Config 4 (SGD Nesterov - BS 32)
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 26 | 10 | 7 | 58 | 0,7222 | 0,7879 | 0,8529 | 0,7536 |
| Layak | 27 | 5 | 7 | 62 | 0,8438 | 0,7941 | 0,9254 | 0,8182 |
| Tidak Layak | 23 | 10 | 11 | 57 | 0,6970 | 0,6765 | 0,8507 | 0,6866 |

### Confusion Matrix 3×3 — Config 4 (SGD Nesterov - BS 32)
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 26 | 0 | 7 |
| Aktual: Layak | 4 | 27 | 3 |
| Aktual: Tidak Layak | 6 | 5 | 23 |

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
- [`gambar/`](gambar/) — kurva pelatihan, grafik metrik, grid & detail confusion matrix skema Rotate
