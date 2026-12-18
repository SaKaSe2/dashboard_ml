# Klasik (SVM) — Skema Original

## Tujuan
Mengevaluasi pendekatan klasik Support Vector Machine (SVM) dengan fitur rekayasa manual
(HOG 1.764 dimensi + statistik tepi 3 dimensi + histogram keabuan 16 bin = 1.783 fitur)
melalui empat skenario kombinasi filter tepi (Sobel/Canny) dan strategi multiclass
(One-vs-One/OvO serta One-vs-Rest/OvR). Pipeline setiap skenario:
`StandardScaler → PCA (95% variansi) → SVM RBF (class_weight='balanced')`.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Original**: Data latih 400 citra Original (tanpa augmentasi); diuji pada 101 citra uji Original.
- Hyperparameter SVM disetel dengan `GridSearchCV` 5-fold stratified (`scoring='f1_macro'`):
  `C ∈ {0.1, 1, 10, 50, 100}`, `gamma ∈ {'scale', 0.001, 0.01}`, `kernel='rbf'`.
- Validasi silang 5-fold model terbaik: Canny + SVM OvR — Seluruh Data Original (N=501) — mean F1-macro
  **0,6508 ± 0,0529** (fold: 0,6238, 0,5800, 0,6900, 0,6300, 0,7300).

## Konfigurasi Varian & Metrik
| Filter | Strategi | Kernel | Best C | Best Gamma | PCA Comps | CV F1-macro | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Canny | OvR | rbf | 10 | scale | 122 | 0,6427 | 0,9950 | 0,6931 | 0,6925 | 0,6928 | 0,6926 | 10,8300 |
| Canny | OvO | rbf | 50 | scale | 122 | 0,6337 | 1,0000 | 0,6832 | 0,6826 | 0,6830 | 0,6824 | 11,0200 |
| Sobel | OvO | rbf | 10 | 0.001 | 202 | 0,6441 | 1,0000 | 0,6733 | 0,6707 | 0,6726 | 0,6716 | 15,2300 |
| Sobel | OvR | rbf | 10 | 0.001 | 202 | 0,6557 | 1,0000 | 0,6535 | 0,6476 | 0,6524 | 0,6487 | 13,0100 |

Model terbaik pada skema ini (akurasi uji tertinggi, lalu F1-macro): **Canny + SVM OvR**
dengan Accuracy **0,6931** dan F1-macro **0,6926** dalam 10,83 detik.

### Metrik Per Kelas — Canny + SVM OvR
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 22 | 12 | 11 | 56 | 0,6471 | 0,6667 | 0,8235 | 0,6567 |
| Layak | 27 | 7 | 7 | 60 | 0,7941 | 0,7941 | 0,8955 | 0,7941 |
| Tidak Layak | 21 | 12 | 13 | 55 | 0,6364 | 0,6176 | 0,8209 | 0,6269 |

### Confusion Matrix 3×3 — Canny + SVM OvR
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 22 | 3 | 8 |
| Aktual: Layak | 3 | 27 | 4 |
| Aktual: Tidak Layak | 9 | 4 | 21 |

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
- [`gambar/`](gambar/) — visualisasi evaluasi skema Original
