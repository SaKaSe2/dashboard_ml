# LoRA — CNN + LoRA — Skema Rotate

## Tujuan
Eksperimen lanjutan Low-Rank Adaptation (LoRA) untuk menguji efisiensi parameter dan akurasi
fine-tuning berperingkat rendah. Adapter LoRA disisipkan pada bobot model terbaik tiap skema:
`CNN Config 5 + LoRA` (Original, Rotate) dan `CNN Config 3 + LoRA` (Flip)

## Split Data & Protokol
- Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji. Data uji (101 citra) selalu berasal dari dataset Original tanpa augmentasi dan dipakai lintas ketiga skema pelatihan.
- Skema **Rotate**: Data latih 400 citra Rotate (augmentasi rotasi sudut kecil ±10°–15°); diuji pada 101 citra uji Original.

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
| Config 5 + LoRA (r=8, alpha=16) | CNN Config 5 (SGD Nesterov - BS 16) | AdamW (LoRA) | 0,0010 | 16 | 1 | 0,9050 | 0,6832 | 0,6820 | 0,6827 | 0,6822 | 75873 | 6,23% | 77,9500 |

Model terbaik pada kombinasi ini: **Config 5 + LoRA (r=8, alpha=16)** dengan Accuracy **0,6832**
dan F1-macro **0,6822** dalam 77,95 detik.

## Metrik Per Kelas
Metrik per kelas untuk kombinasi ini tidak dilaporkan di dokumen eksperimen LoRA. Hanya ringkasan metrik makro pada tabel di atas yang tersedia; confusion matrix lengkap tidak tersedia.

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


- `gambar/` — dokumen eksperimen LoRA tidak menyertakan gambar evaluasi terpisah (hanya tabel)
