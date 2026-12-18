# Klasik (SVM) — Skema Flip

## Tujuan
Mengevaluasi pendekatan klasik Support Vector Machine (SVM) dengan fitur rekayasa manual
(HOG 1.764 dimensi + statistik tepi 3 dimensi + histogram keabuan 16 bin = 1.783 fitur)
melalui empat skenario kombinasi filter tepi (Sobel/Canny) dan strategi multiclass
(One-vs-One/OvO serta One-vs-Rest/OvR). Pipeline setiap skenario:
`StandardScaler → PCA (95% variansi) → SVM RBF (class_weight='balanced')`.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Flip**: Data latih 400 citra Flip (augmentasi pencerminan horizontal); diuji pada 101 citra uji Original.
- Hyperparameter SVM disetel dengan `GridSearchCV` 5-fold stratified (`scoring='f1_macro'`):
  `C ∈ {0.1, 1, 10, 50, 100}`, `gamma ∈ {'scale', 0.001, 0.01}`, `kernel='rbf'`.
- Validasi silang 5-fold model terbaik: Sobel + SVM OvO — Data Latih Flip (n=400) — mean F1-macro
  **0,6425 ± 0,0423** (fold: 0,7125, 0,6500, 0,6125, 0,5875, 0,6500).

## Konfigurasi Varian & Metrik
| Filter | Strategi | Kernel | Best C | Best Gamma | PCA Comps | CV F1-macro | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sobel | OvO | rbf | 10 | 0.001 | 202 | 0,6413 | 1,0000 | 0,5149 | 0,5181 | 0,5160 | 0,5029 | 11,6500 |
| Sobel | OvR | rbf | 10 | 0.001 | 202 | 0,6502 | 1,0000 | 0,5149 | 0,5053 | 0,5160 | 0,4929 | 12,0800 |
| Canny | OvR | rbf | 10 | scale | 123 | 0,6356 | 0,9925 | 0,4554 | 0,4663 | 0,4537 | 0,4523 | 12,0800 |
| Canny | OvO | rbf | 50 | scale | 123 | 0,6389 | 1,0000 | 0,3960 | 0,4348 | 0,3963 | 0,4042 | 11,2000 |

Model terbaik pada skema ini (akurasi uji tertinggi, lalu F1-macro): **Sobel + SVM OvO**
dengan Accuracy **0,5149** dan F1-macro **0,5029** dalam 11,65 detik.

### Metrik Per Kelas — Sobel + SVM OvO
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 21 | 27 | 12 | 41 | 0,4375 | 0,6364 | 0,6029 | 0,5185 |
| Layak | 22 | 11 | 12 | 56 | 0,6667 | 0,6471 | 0,8358 | 0,6567 |
| Tidak Layak | 9 | 11 | 25 | 56 | 0,4500 | 0,2647 | 0,8358 | 0,3333 |

### Confusion Matrix 3×3 — Sobel + SVM OvO
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 21 | 5 | 7 |
| Aktual: Layak | 8 | 22 | 4 |
| Aktual: Tidak Layak | 19 | 6 | 9 |

Matriks lengkap juga tersedia di [`confusion_matrix.csv`](confusion_matrix.csv) dan metrik per kelas di
[`metrik_per_kelas.csv`](metrik_per_kelas.csv). Data mentah seluruh varian ada di [`metrik.csv`](metrik.csv).

## Provenance
- Sumber angka: 255,259,265_Machine_Learning_7D (1).ipynb - Bab I (salinan notebook bersih: `../../kode/notebook_eksperimen.ipynb`).
- Status protokol: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.
- Angka di halaman dashboard dan arsip ini sengaja tidak diubah sampai pelatihan ulang protokol `VAL_RATIO` dijalankan.

## Artefak Live Testing Terkait
| Varian Live Testing | Artefak | Status di repo |
| --- | --- | --- |
| Klasik · Canny + OvR Original | `svm_best.joblib` | Tidak di-commit (Drive/`saved_models/`) |
| Klasik · Canny + OvO Original | `svm_alt.joblib` | Tidak di-commit (Drive/`saved_models/`; dilatih notebook `Model/live_testing`) |

Catatan: model terbaik Flip/Rotate (Sobel + SVM OvO) tidak disertakan sebagai varian Live Testing;
katalog Live Testing memilih Canny + OvR/OvO Original agar perbandingan antar pendekatan adil berada
pada skema Original.

## Berkas
- [`metrik.csv`](metrik.csv) — seluruh varian skenario dan metriknya
- [`metrik_per_kelas.csv`](metrik_per_kelas.csv) — metrik per kelas model terbaik
- [`confusion_matrix.csv`](confusion_matrix.csv) — confusion matrix model terbaik
- [`gambar/`](gambar/) — visualisasi evaluasi skema Flip
