# Pendekatan I — Klasik (SVM)

Pendekatan klasik menggunakan ekstraksi fitur rekayasa manual (HOG + statistik tepi + histogram)
dan classifier SVM. Notebook eksperimen lengkap (Bab I Klasik + Bab II CNN + Bab III TL) tersimpan
di [`kode/notebook_eksperimen.ipynb`](kode/notebook_eksperimen.ipynb) sebagai salinan bersih tanpa output
dari notebook sumber di folder Downloads.

## Ringkasan Benchmark (Data Uji Original, n = 101)
| Pendekatan | Dataset | Model Terbaik | Parameter | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Klasik (SVM) | Original | Canny + SVM OvR | 1783 | 0,6931 | 0,6925 | 0,6928 | 0,6926 | 10,8300 |
| Klasik (SVM) | Flip | Sobel + SVM OvO | 1783 | 0,5149 | 0,5181 | 0,5160 | 0,5029 | 11,6500 |
| Klasik (SVM) | Rotate | Sobel + SVM OvO | 1783 | 0,6733 | 0,6679 | 0,6720 | 0,6691 | 11,1300 |

## Eksperimen per Skema Dataset
| Skema | Folder | Model Terbaik | Accuracy |
| --- | --- | --- | --- |
| Original | [`eksperimen/original/`](eksperimen/original/README.md) | Canny + SVM OvR | 0,6931 |
| Flip | [`eksperimen/flip/`](eksperimen/flip/README.md) | Sobel + SVM OvO | 0,5149 |
| Rotate | [`eksperimen/rotate/`](eksperimen/rotate/README.md) | Sobel + SVM OvO | 0,6733 |

## Gambar Bersama
- [`gambar/01_preprocessing_dan_deteksi_tepi.png`](gambar/01_preprocessing_dan_deteksi_tepi.png)
- [`gambar/11_perbandingan_akhir_3_dataset.png`](gambar/11_perbandingan_akhir_3_dataset.png)
- [`gambar/12_sampel_prediksi_citra_tunggal.png`](gambar/12_sampel_prediksi_citra_tunggal.png)

## Provenance
- Sumber: 255,259,265_Machine_Learning_7D (1).ipynb - Bab I
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Status: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.

## Artefak Live Testing
`svm_best.joblib` (Canny + OvR Original) dan `svm_alt.joblib` (Canny + OvO Original).
File model biner tidak di-commit ke git; lihat [`../live_testing/README.md`](../live_testing/README.md).
