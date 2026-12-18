# Pendekatan II — Deep Learning (Custom CNN)

Custom CNN 3-channel (64×64×3) dengan lima konfigurasi hyperparameter. Notebook sumber yang sama
dengan pendekatan Klasik (Bab II) disalin bersih di
[`kode/notebook_eksperimen.ipynb`](kode/notebook_eksperimen.ipynb).

## Ringkasan Benchmark (Data Uji Original, n = 101)
| Pendekatan | Dataset | Model Terbaik | Parameter | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deep Learning (CNN) | Original | CNN Config 4 (SGD Nesterov) | 1143299 | 0,7624 | 0,7692 | 0,7632 | 0,7596 | 21,1000 |
| Deep Learning (CNN) | Flip | CNN Config 4 (SGD Nesterov) | 1143299 | 0,7030 | 0,7041 | 0,7014 | 0,6971 | 15,6900 |
| Deep Learning (CNN) | Rotate | CNN Config 4 (SGD Nesterov) | 1143299 | 0,7525 | 0,7543 | 0,7528 | 0,7528 | 17,4700 |

## Eksperimen per Skema Dataset
| Skema | Folder | Model Terbaik | Accuracy |
| --- | --- | --- | --- |
| Original | [`eksperimen/original/`](eksperimen/original/README.md) | CNN Config 4 (SGD Nesterov) | 0,7624 |
| Flip | [`eksperimen/flip/`](eksperimen/flip/README.md) | CNN Config 4 (SGD Nesterov) | 0,7030 |
| Rotate | [`eksperimen/rotate/`](eksperimen/rotate/README.md) | CNN Config 4 (SGD Nesterov) | 0,7525 |

## Gambar Bersama
- [`gambar/01_preprocessing_tensor_3channel.png`](gambar/01_preprocessing_tensor_3channel.png)
- [`gambar/02_perbandingan_akhir_3_dataset.png`](gambar/02_perbandingan_akhir_3_dataset.png)

## Provenance
- Sumber: 255,259,265_Machine_Learning_7D (1).ipynb - Bab II
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Status: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.

## Artefak Live Testing
`cnn_best.keras` + `cnn_norm_stats.npz` (Config 4 Original) dan `cnn_alt.keras` +
`cnn_alt_norm_stats.npz` (Config 3 Original). Lihat [`../live_testing/README.md`](../live_testing/README.md).
