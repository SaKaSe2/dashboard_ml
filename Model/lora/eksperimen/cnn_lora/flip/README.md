# LoRA — CNN + LoRA — Skema Flip

## Tujuan
Eksperimen lanjutan Low-Rank Adaptation (LoRA) untuk menguji efisiensi parameter dan akurasi
fine-tuning berperingkat rendah. Adapter LoRA disisipkan pada bobot model terbaik tiap skema:
`CNN Config 5 + LoRA` (Original, Rotate) dan `CNN Config 3 + LoRA` (Flip)

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Flip**: Data latih 400 citra Flip (augmentasi pencerminan horizontal); diuji pada 101 citra uji Original.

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
| Config 3 + LoRA (r=8, alpha=16) | CNN Config 3 (AdamW - Regularized) | AdamW (LoRA) | 0,0010 | 16 | 10 | 0,9950 | 0,7228 | 0,7225 | 0,7225 | 0,7224 | 75873 | 6,23% | 122,1400 |

Model terbaik pada kombinasi ini: **Config 3 + LoRA (r=8, alpha=16)** dengan Accuracy **0,7228**
dan F1-macro **0,7224** dalam 122,14 detik.

## Metrik Per Kelas
### Metrik Per Kelas — CNN Config 3 + LoRA
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score | Support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 23 | 9 | 10 | 59 | 0,7188 | 0,6970 | 0,8676 | 0,7077 | 33 |
| Layak | 26 | 9 | 8 | 58 | 0,7429 | 0,7647 | 0,8657 | 0,7536 | 34 |
| Tidak Layak | 24 | 10 | 10 | 57 | 0,7059 | 0,7059 | 0,8507 | 0,7059 | 34 |

Confusion matrix 3×3 lengkap tidak tersedia di dokumen eksperimen; angka di atas direkonstruksi dari TP/FP/FN/TN per kelas yang dilaporkan.

## Provenance
- Sumber angka: 255,259,265_Machine Learning 7D (2).docx — Bab LoRA (CNN+LoRA & TL+LoRA).
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji; 101 citra uji Original dipakai lintas skema.
- Status: **legacy**.
- Catatan: Eksperimen LoRA dijalankan di atas model terbaik tiap skema. Selisih TL+LoRA pada tabel delta dibandingkan terhadap run TL standard dokumen eksperimen (VGG16 73,27%), bukan tabel TL legacy dashboard. Confusion matrix lengkap LoRA tidak tersedia; hanya metrik per kelas pada dataset tertentu.

## Artefak Live Testing
- Varian Live Testing terkait: `cnn_lora_best.keras` + `cnn_lora_norm_stats.npz` (varian Live Testing LoRA · CNN Config 3+LoRA Flip).
File model biner tidak di-commit ke git; lihat [`../../../live_testing/README.md`](../../../live_testing/README.md).

## Berkas
- [`metrik.csv`](metrik.csv) — detail metrik makro kombinasi ini

- [`metrik_per_kelas.csv`](metrik_per_kelas.csv) — metrik per kelas yang dilaporkan
- `gambar/` — dokumen eksperimen LoRA tidak menyertakan gambar evaluasi terpisah (hanya tabel)
