# LoRA — Transfer Learning + LoRA — Skema Rotate

## Tujuan
Eksperimen lanjutan Low-Rank Adaptation (LoRA) untuk menguji efisiensi parameter dan akurasi
fine-tuning berperingkat rendah. Adapter LoRA disisipkan pada bobot model terbaik tiap skema:
`VGG16 + LoRA` untuk ketiga skema; arsitektur lain (ResNet50, MobileNetV2) dilaporkan pada tabel delta.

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
| Arsitektur | Layer LoRA | Parameter LoRA | Parameter Dilatih | Persentase dari Total | Optimizer | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGG16 | 3 | 122880 | 256515 | 1,71% | AdamW (LoRA) | 20 | 0,9625 | 0,7426 | 0,7524 | 0,7424 | 0,7371 | 3846,4000 |

Model terbaik pada kombinasi ini: **VGG16 + LoRA** dengan Accuracy **0,7426**
dan F1-macro **0,7371** dalam 3846,40 detik.

## Perbandingan dengan TL Standard (Dokumen)
| Arsitektur | Akurasi TL Standard Dokumen (%) | Selisih LoRA (poin %) |
| --- | --- | --- |
| ResNet50 | 70,30 | -1,98 |
| VGG16 | 73,27 | 0,99 |
| MobileNetV2 | 67,33 | 2,97 |

Catatan penting: delta dihitung terhadap akurasi TL standard pada **dokumen eksperimen LoRA**
(basis VGG16 = 73,27% untuk semua dataset), **bukan** terhadap tabel Transfer Learning legacy di dashboard
(71,29% / 72,28% / 74,26%). Karena itu selisih pada tabel di atas tidak dapat dijumlahkan langsung
dengan angka benchmark TL dashboard.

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
- [`delta_arsitektur.csv`](delta_arsitektur.csv) — akurasi TL standard dokumen dan selisih LoRA per arsitektur

- `gambar/` — dokumen eksperimen LoRA tidak menyertakan gambar evaluasi terpisah (hanya tabel)
