# Transfer Learning — Skema Flip

## Tujuan
Membandingkan tiga arsitektur pretrained ImageNet (ResNet50, VGG16, MobileNetV2) sebagai
backbone beku dengan classifier head dual-pooling kustom (GlobalAveragePooling + GlobalMaxPooling →
Concatenate → LayerNormalization → Dropout → Dense 128 ReLU L2 1e-3 → Dropout → Dense 3 softmax)
pada input 3-kanal 128×128×3 (`[LAB L+CLAHE, Sobel, Canny]`, `preprocess_input` sesuai arsitektur).
ResNet50: RMSprop LR 0.0008; VGG16: Adam LR 0.001; MobileNetV2: SGD Nesterov LR 0.005;
batch size 16, maksimal 35 epoch, EarlyStopping patience 10 dan ReduceLROnPlateau patience 4.

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Flip**: Data latih 400 citra Flip (augmentasi pencerminan horizontal); diuji pada 101 citra uji Original.
- Validasi internal dipisahkan dari data latih (`VAL_RATIO = 0.2`); 101 data uji tidak
  dipakai untuk callback dan hanya dievaluasi di akhir.

## Konfigurasi Varian & Metrik
| Arsitektur | Total Params | Trainable Head | Optimizer | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGG16 | 14848323 | 133635 | Adam (LR=0.001) | 22 | 0,8025 | 0,7228 | 0,7187 | 0,7222 | 0,7188 | 101,9100 |
| ResNet50 | 24120707 | 532995 | RMSprop (LR=0.0008) | 13 | 0,8525 | 0,7129 | 0,7106 | 0,7124 | 0,7112 | 44,6700 |
| MobileNetV2 | 2591299 | 333315 | SGD (LR=0.005) | 29 | 0,9100 | 0,7030 | 0,7017 | 0,7011 | 0,6941 | 30,7000 |

Model terbaik pada skema ini: **VGG16** dengan Accuracy
**0,7228**, F1-macro **0,7188**, waktu 101,91 detik
(benchmark dashboard: VGG16 (Adam)).

### Metrik Per Kelas — VGG16 (Adam)
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 22 | 11 | 11 | 57 | 0,6667 | 0,6667 | 0,8382 | 0,6667 |
| Layak | 30 | 8 | 4 | 59 | 0,7895 | 0,8824 | 0,8806 | 0,8333 |
| Tidak Layak | 21 | 9 | 13 | 58 | 0,7000 | 0,6176 | 0,8657 | 0,6562 |

### Confusion Matrix 3×3 — VGG16 (Adam)
| Aktual \ Prediksi | Prediksi: Cukup Layak | Prediksi: Layak | Prediksi: Tidak Layak |
| --- | --- | --- | --- |
| Aktual: Cukup Layak | 22 | 3 | 8 |
| Aktual: Layak | 3 | 30 | 1 |
| Aktual: Tidak Layak | 8 | 5 | 21 |

## Provenance
- Sumber angka: Machine_Learning_7D_Transfer_Learning.ipynb (salinan bersih: `../../kode/notebook_eksperimen.ipynb`).
- Status protokol: **legacy** — Angka berasal dari run sebelum validation set dipisahkan dari data uji: EarlyStopping dan ReduceLROnPlateau memakai data uji, sehingga akurasi cenderung optimistis. Jalankan ulang pelatihan dengan protokol VAL_RATIO, lalu perbarui tabel dan ubah status menjadi 'final'.

## Artefak Live Testing Terkait
| Varian Live Testing | Artefak | Keterangan |
| --- | --- | --- |
| TL · ResNet50 Rotate | `tl_best.keras` | Artefak legacy di Drive/`saved_models/` |
| TL · VGG16 Rotate | `tl_alt.keras` | Dilatih notebook `Model/live_testing` (unggah ke Drive setelah run) |

Artefak LoRA (`tl_lora_best.keras`, `cnn_lora_best.keras`) berada di pendekatan IV — lihat
[`../../lora/README.md`](../../lora/README.md).

## Berkas
- [`metrik.csv`](metrik.csv), [`metrik_per_kelas.csv`](metrik_per_kelas.csv), [`confusion_matrix.csv`](confusion_matrix.csv)
- [`gambar/`](gambar/) — gambar khusus skema ini (bila ada); gambar bersama di [`../../gambar/`](../../gambar/)
