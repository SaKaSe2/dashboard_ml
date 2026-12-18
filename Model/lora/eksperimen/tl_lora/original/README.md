# LoRA — Transfer Learning + LoRA — Skema Original

## Tujuan
Eksperimen lanjutan Low-Rank Adaptation (LoRA) untuk menguji efisiensi parameter dan akurasi
fine-tuning berperingkat rendah. Adapter LoRA disisipkan pada bobot model terbaik tiap skema:
`VGG16 + LoRA` untuk ketiga skema; arsitektur lain (ResNet50, MobileNetV2) dilaporkan pada tabel delta.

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
| Arsitektur | Layer LoRA | Parameter LoRA | Parameter Dilatih | Persentase dari Total | Optimizer | Best Epoch | Train Acc | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGG16 | 3 | 122880 | 256515 | 1,71% | AdamW (LoRA) | 26 | 0,9850 | 0,7624 | 0,7627 | 0,7623 | 0,7581 | 4429,4000 |

Model terbaik pada kombinasi ini: **VGG16 + LoRA** dengan Accuracy **0,7624**
dan F1-macro **0,7581** dalam 4429,40 detik.

## Perbandingan dengan TL Standard (Dokumen)
| Arsitektur | Akurasi TL Standard Dokumen (%) | Selisih LoRA (poin %) |
| --- | --- | --- |
| ResNet50 | 73,27 | 0,00 |
| VGG16 | 73,27 | 2,97 |
| MobileNetV2 | 69,31 | 3,96 |

Catatan penting: delta dihitung terhadap akurasi TL standard pada **dokumen eksperimen LoRA**
(basis VGG16 = 73,27% untuk semua dataset), **bukan** terhadap tabel Transfer Learning legacy di dashboard
(71,29% / 72,28% / 74,26%). Karena itu selisih pada tabel di atas tidak dapat dijumlahkan langsung
dengan angka benchmark TL dashboard.

## Metrik Per Kelas
### Metrik Per Kelas — VGG16 + LoRA
| Kelas | TP | FP | FN | TN | Precision | Recall | Specificity | F1-Score | Support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cukup Layak | 25 | 11 | 8 | 57 | 0,6944 | 0,7576 | 0,8382 | 0,7246 | 33 |
| Layak | 31 | 7 | 3 | 60 | 0,8158 | 0,9118 | 0,8955 | 0,8611 | 34 |
| Tidak Layak | 21 | 6 | 13 | 61 | 0,7778 | 0,6176 | 0,9104 | 0,6885 | 34 |

Confusion matrix 3×3 lengkap tidak tersedia di dokumen eksperimen; angka di atas direkonstruksi dari TP/FP/FN/TN per kelas yang dilaporkan.

## Provenance
- Sumber angka: 255,259,265_Machine Learning 7D (2).docx — Bab LoRA (CNN+LoRA & TL+LoRA).
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji; 101 citra uji Original dipakai lintas skema.
- Status: **legacy**.
- Catatan: Eksperimen LoRA dijalankan di atas model terbaik tiap skema. Selisih TL+LoRA pada tabel delta dibandingkan terhadap run TL standard dokumen eksperimen (VGG16 73,27%), bukan tabel TL legacy dashboard. Confusion matrix lengkap LoRA tidak tersedia; hanya metrik per kelas pada dataset tertentu.

## Artefak Live Testing
- Varian Live Testing terkait: `tl_lora_best.keras` (varian Live Testing LoRA · VGG16+LoRA Original).
File model biner tidak di-commit ke git; lihat [`../../../live_testing/README.md`](../../../live_testing/README.md).

## Berkas
- [`metrik.csv`](metrik.csv) — detail metrik makro kombinasi ini
- [`delta_arsitektur.csv`](delta_arsitektur.csv) — akurasi TL standard dokumen dan selisih LoRA per arsitektur
- [`metrik_per_kelas.csv`](metrik_per_kelas.csv) — metrik per kelas yang dilaporkan
- `gambar/` — dokumen eksperimen LoRA tidak menyertakan gambar evaluasi terpisah (hanya tabel)
