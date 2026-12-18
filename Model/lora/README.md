# Pendekatan IV — LoRA (Low-Rank Adaptation)

Pendekatan keempat menambahkan adapter LoRA (r=8, alpha=16) pada dua jalur:
**CNN + LoRA** (adapter pada Custom CNN) dan **Transfer Learning + LoRA** (adapter pada backbone TL).
Seluruh angka berasal dari dokumen `255,259,265_Machine Learning 7D (2).docx` (Bab LoRA).

## Ringkasan Benchmark LoRA (Data Uji Original, n = 101)
| Pendekatan | Dataset | Model Terbaik | Parameter | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Waktu (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | Original | VGG16 + LoRA (r=8) | 14848323 | 0,7624 | 0,7627 | 0,7623 | 0,7581 | 4429,4000 |
| LoRA | Flip | CNN Config 3 + LoRA | 1218212 | 0,7228 | 0,7225 | 0,7225 | 0,7224 | 122,1400 |
| LoRA | Rotate | VGG16 + LoRA (r=8) | 14848323 | 0,7426 | 0,7524 | 0,7424 | 0,7371 | 3846,4000 |

## Konfigurasi Global
| rank | alpha | optimizer | learning_rate | batch_size | weight_decay |
| --- | --- | --- | --- | --- | --- |
| 8 | 16 | AdamW | 0,0010 | 16 | 0,0010 |

## Eksperimen
| Sub-Pendekatan | Original | Flip | Rotate |
| --- | --- | --- | --- |
| CNN + LoRA | [`eksperimen/cnn_lora/original/`](eksperimen/cnn_lora/original/README.md) | [`eksperimen/cnn_lora/flip/`](eksperimen/cnn_lora/flip/README.md) | [`eksperimen/cnn_lora/rotate/`](eksperimen/cnn_lora/rotate/README.md) |
| TL + LoRA | [`eksperimen/tl_lora/original/`](eksperimen/tl_lora/original/README.md) | [`eksperimen/tl_lora/flip/`](eksperimen/tl_lora/flip/README.md) | [`eksperimen/tl_lora/rotate/`](eksperimen/tl_lora/rotate/README.md) |

## Parameter Adapter LoRA TL
| Arsitektur | Layer LoRA | Parameter LoRA | Parameter Dilatih | Persentase dari Total |
| --- | --- | --- | --- | --- |
| ResNet50 | 10 | 262144 | 795139 | 3,26% |
| VGG16 | 3 | 122880 | 256515 | 1,71% |
| MobileNetV2 | 3 | 32000 | 365315 | 13,93% |

## Delta Akurasi TL + LoRA vs TL Standard Dokumen (poin %)
| Dataset | ResNet50 | VGG16 | MobileNetV2 |
| --- | --- | --- | --- |
| Original | 0,00 | 2,97 | 3,96 |
| Flip | 0,99 | -1,98 | 2,97 |
| Rotate | -1,98 | 0,99 | 2,97 |

Catatan: delta dihitung terhadap TL standard dokumen eksperimen LoRA (VGG16 = 73,27% untuk semua
dataset), bukan terhadap tabel Transfer Learning legacy dashboard.

## Provenance
- Sumber: 255,259,265_Machine Learning 7D (2).docx — Bab LoRA (CNN+LoRA & TL+LoRA)
- Protokol split: Stratified 80:20 pada 501 citra Original (SEED=42): 400 latih / 101 uji; 101 citra uji Original dipakai lintas skema.
- Status: **legacy**
- Catatan: Eksperimen LoRA dijalankan di atas model terbaik tiap skema. Selisih TL+LoRA pada tabel delta dibandingkan terhadap run TL standard dokumen eksperimen (VGG16 73,27%), bukan tabel TL legacy dashboard. Confusion matrix lengkap LoRA tidak tersedia; hanya metrik per kelas pada dataset tertentu.

## Artefak Live Testing
`tl_lora_best.keras` (VGG16+LoRA Original) dan `cnn_lora_best.keras` + `cnn_lora_norm_stats.npz`
(CNN Config 3+LoRA Flip) — dilatih lewat notebook [`../live_testing/Train_Live_Testing_Models_Colab.ipynb`](../live_testing/Train_Live_Testing_Models_Colab.ipynb).
