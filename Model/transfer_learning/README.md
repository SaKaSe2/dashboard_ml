# Pendekatan III — Transfer Learning

Tiga arsitektur pretrained (ResNet50, VGG16, MobileNetV2) dengan classifier head dual-pooling.
Notebook sumber dengan perbaikan split validasi internal (`VAL_RATIO`) disalin bersih di
[`kode/notebook_eksperimen.ipynb`](kode/notebook_eksperimen.ipynb).

## Ringkasan Benchmark (Data Uji Original, n = 101)
| Pendekatan | Dataset | Model Terbaik | Parameter | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transfer Learning | Original | ResNet50 (RMSprop) | 24120707 | 0,7129 | 0,7307 | 0,7136 | 0,7077 | 64,3000 |
| Transfer Learning | Flip | VGG16 (Adam) | 14848323 | 0,7228 | 0,7187 | 0,7222 | 0,7188 | 101,9100 |
| Transfer Learning | Rotate | ResNet50 (RMSprop) | 24120707 | 0,7426 | 0,7410 | 0,7427 | 0,7405 | 47,5800 |

## Eksperimen per Skema Dataset
| Skema | Folder | Model Terbaik | Accuracy |
| --- | --- | --- | --- |
| Original | [`eksperimen/original/`](eksperimen/original/README.md) | ResNet50 (RMSprop) | 0,7129 |
| Flip | [`eksperimen/flip/`](eksperimen/flip/README.md) | VGG16 (Adam) | 0,7228 |
| Rotate | [`eksperimen/rotate/`](eksperimen/rotate/README.md) | ResNet50 (RMSprop) | 0,7426 |

## Gambar Bersama
- [`gambar/02_learning_curves_tl.png`](gambar/02_learning_curves_tl.png)
- [`gambar/03_grafik_perbandingan_arsitektur.png`](gambar/03_grafik_perbandingan_arsitektur.png)
- [`gambar/04_grid_confusion_matrix_arsitektur.png`](gambar/04_grid_confusion_matrix_arsitektur.png)

## Provenance
- Sumber: Machine_Learning_7D_Transfer_Learning.ipynb
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Status: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.

## Artefak Live Testing
`tl_best.keras` (ResNet50 Rotate) dan `tl_alt.keras` (VGG16 Rotate). Lihat
[`../live_testing/README.md`](../live_testing/README.md).
