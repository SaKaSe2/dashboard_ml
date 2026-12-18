# Klasik (SVM) — Skema Rotate

## Tujuan
Mengevaluasi pendekatan klasik Support Vector Machine (SVM) dengan fitur rekayasa manual
(HOG 1.764 dimensi + statistik tepi 3 dimensi + histogram keabuan 16 bin = 1.783 fitur)
melalui empat skenario kombinasi filter tepi (Sobel/Canny) dan strategi multiclass
(One-vs-One/OvO serta One-vs-Rest/OvR). Pipeline setiap skenario:
`StandardScaler → PCA (95% variansi) → SVM RBF (class_weight='balanced')`.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Rotate**: Data latih 400 citra Rotate (augmentasi rotasi sudut kecil ±10°–15°); diuji pada 101 citra uji Original.
- Hyperparameter SVM disetel dengan `GridSearchCV` 5-fold stratified (`scoring='f1_macro'`):
  `C ∈ {0.1, 1, 10, 50, 100}`, `gamma ∈ {'scale', 0.001, 0.01}`, `kernel='rbf'`.
- Validasi silang 5-fold model terbaik: Sobel + SVM OvO — Data Latih Rotate (n=400) — mean F1-macro
  **0,6050 ± 0,0465** (fold: 0,6625, 0,5500, 0,5500, 0,6250, 0,6375).

## Konfigurasi Varian & Metrik
| Filter | Strategi | Kernel | Best C | Best Gamma | PCA Comps | CV F1-macro | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sobel | OvO | rbf | 10 | 0.001 | 203 | 0,6037 | 1,0000 | 0,6733 | 0,6679 | 0,6720 | 0,6691 | 11,1300 |
| Sobel | OvR | rbf | 10 | 0.001 | 203 | 0,5920 | 1,0000 | 0,6733 | 0,6647 | 0,6714 | 0,6636 | 12,4700 |
| Canny | OvO | rbf | 10 | scale | 128 | 0,5938 | 0,9875 | 0,6634 | 0,6630 | 0,6625 | 0,6605 | 11,7400 |
| Canny | OvR | rbf | 10 | 0.001 | 128 | 0,5886 | 0,9825 | 0,6238 | 0,6186 | 0,6224 | 0,6171 | 12,3100 |

Model terbaik pada skema ini (akurasi uji tertinggi, lalu F1-macro): **Sobel + SVM OvO**
dengan Accuracy **0,6733** dan F1-macro **0,6691** dalam 11,13 detik.

### Metrik Per Kelas — Sobel + SVM OvO
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 18 | 12 | 15 | 56 | 0,6000 | 0,5455 | 0,8235 | 0,5714 |
| Layak | 28 | 9 | 6 | 58 | 0,7568 | 0,8235 | 0,8657 | 0,7887 |
| Tidak Layak | 22 | 12 | 12 | 55 | 0,6471 | 0,6471 | 0,8209 | 0,6471 |

### Confusion Matrix 3×3 — Sobel + SVM OvO
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 18 | 4 | 11 |
| Aktual: Layak | 5 | 28 | 1 |
| Aktual: Tidak Layak | 7 | 5 | 22 |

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
- [`gambar/`](gambar/) — visualisasi evaluasi skema Rotate
