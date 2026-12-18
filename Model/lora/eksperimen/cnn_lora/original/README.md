# LoRA — CNN + LoRA — Skema Original

## Tujuan
Eksperimen lanjutan Low-Rank Adaptation (LoRA) untuk menguji efisiensi parameter dan akurasi
fine-tuning berperingkat rendah. Adapter LoRA disisipkan pada bobot model terbaik tiap skema:
`CNN Config 5 + LoRA` (Original, Rotate) dan `CNN Config 3 + LoRA` (Flip)

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Original**: Data latih 400 citra Original (tanpa augmentasi); diuji pada 101 citra uji Original.

## Konfigurasi Adapter LoRA
- Rank `r = 8`, scaling `alpha = 16` (faktor skala alpha/r = 2.0).
- Optimizer `AdamW`, learning rate 0.001, batch size 16, weight decay 0.001.
- Rumus pembaruan bobot: `W' = W0 + (alpha / r) * B @ A`; bobot dasar dibekukan.

### Parameter Adapter LoRA per Arsitektur TL
| Arsitektur | Layer LoRA | Parameter LoRA | Parameter Dilatih | Persentase dari Total |
| --- | --- | --- | --- | --- |
| ResNet50 | 10 | 262144 | 795139 | 3,26% |
| VGG16 | 3 | 122880 | 256515 | 1,71% |
| MobileNetV2 | 3 | 32000 | 365315 | 13,93% |

## Metrik Makro
| Konfigurasi | Basis | Optimizer | Learning Rate | Batch Size | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Parameter Dilatih | Persentase Parameter | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config 5 + LoRA (r=8, alpha=16) | CNN Config 5 (SGD Nesterov - BS 16) | AdamW (LoRA) | 0,0010 | 16 | 1 | 0,8975 | 0,6931 | 0,6941 | 0,6922 | 0,6923 | 75873 | 6,23% | 80,7500 |

Model terbaik pada kombinasi ini: **Config 5 + LoRA (r=8, alpha=16)** dengan Accuracy **0,6931**
dan F1-macro **0,6923** dalam 80,75 detik.

## Metrik Per Kelas
### Metrik Per Kelas — CNN Config 5 + LoRA
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score | Support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 20 | 10 | 13 | 58 | 0,6667 | 0,6061 | 0,8529 | 0,6349 | 33 |
| Layak | 27 | 7 | 7 | 60 | 0,7941 | 0,7941 | 0,8955 | 0,7941 | 34 |
| Tidak Layak | 23 | 14 | 11 | 53 | 0,6216 | 0,6765 | 0,7910 | 0,6479 | 34 |

Confusion matrix 3×3 lengkap tidak tersedia di dokumen eksperimen; angka di atas direkonstruksi dari TP/FP/FN/TN per kelas yang dilaporkan.

## Provenance
- Sumber angka: 255,259,265_Machine Learning 7D (2).docx — Bab LoRA (CNN+LoRA & TL+LoRA).
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji; 101 citra uji Original dipakai lintas skema.
- Status: **legacy**.
- Catatan: Eksperimen LoRA dijalankan di atas model terbaik tiap skema. Selisih TL+LoRA pada tabel delta dibandingkan terhadap run TL standard dokumen eksperimen (VGG16 73,27%), bukan tabel TL legacy dashboard. Confusion matrix lengkap LoRA tidak tersedia; hanya metrik per kelas pada dataset tertentu.

## Artefak Live Testing
- Tidak ada varian Live Testing untuk kombinasi ini (katalog Live Testing memilih model LoRA terbaik Original dan pembanding Flip).
File model biner tidak di-commit ke git; lihat [`../../../live_testing/README.md`](../../../live_testing/README.md).

## Berkas
- [`metrik.csv`](metrik.csv) — detail metrik makro kombinasi ini

- [`metrik_per_kelas.csv`](metrik_per_kelas.csv) — metrik per kelas yang dilaporkan
- `gambar/` — dokumen eksperimen LoRA tidak menyertakan gambar evaluasi terpisah (hanya tabel)
