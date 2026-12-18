# Live Testing — Pelatihan 5 Artefak Model Baru (Google Colab)

Dashboard membandingkan **2 model per pendekatan** (total 8 varian). Tiga di antaranya sudah
memakai artefak legacy di Drive, sedangkan lima artefak lain belum tersedia dan dilatih melalui
notebook [`Train_Live_Testing_Models_Colab.ipynb`](Train_Live_Testing_Models_Colab.ipynb).

## Daftar 5 Artefak yang Dilatih
| No | Artefak | Varian Live Testing | Skema | Ringkasan |
| --- | --- | --- | --- | --- |
| 1 | `svm_alt.joblib` | Klasik · Canny + OvO Original | Original | SVM RBF C=50, Canny, `StandardScaler → PCA 95% → OneVsOneClassifier`, 400 latih / 101 uji |
| 2 | `cnn_alt.keras` + `cnn_alt_norm_stats.npz` | CNN · Config 3 Original | Original | CNN Config 3 (AdamW lr 0.001, BS 16, Dropout 0.4), 5-fold arsitektur sama dengan Config 4 |
| 3 | `tl_alt.keras` | TL · VGG16 Rotate | Rotate | VGG16 beku + head dual-pooling (Adam lr 0.001, BS 16, Dropout 0.4) |
| 4 | `tl_lora_best.keras` | LoRA · VGG16+LoRA Original | Original | Adapter LoRA rank 8 alpha 16 pada 3 lapisan konvolusi terakhir VGG16 (`block5_conv1..3`) + head dilatih (AdamW lr 0.001, BS 16, WD 1e-3) |
| 5 | `cnn_lora_best.keras` + `cnn_lora_norm_stats.npz` | LoRA · CNN Config 3+LoRA Flip | Flip | CNN Config 3 (Flip) dibekukan, adapter LoRA rank 8 alpha 16 disisipkan pada lapisan Conv2D/Dense lalu dilatih (AdamW lr 0.001, BS 16) |

## Protokol Pelatihan
- Split sama dengan dashboard: `train_test_split` stratified 80:20 pada 501 citra Original
  (`SEED = 42`) → 400 latih (dipisah lagi menjadi 320 fit / 80 validasi internal dengan
  `VAL_RATIO = 0.2`) dan 101 uji Original.
- **Validasi internal tidak memakai data uji.** EarlyStopping & ReduceLROnPlateau hanya melihat
  subset validasi; 101 data uji dievaluasi sekali di akhir.
- Preprocessing memakai fungsi dari `Dashboard/utils_inference.py`
  (`extract_classical_features`, `preprocess_cnn_tensor`, `preprocess_tl_tensor`) agar identik
  dengan dashboard.
- Bobot LoRA **di-merge ke bobot dasar sebelum disimpan** (`W' = W0 + (alpha/r) · B @ A`), sehingga
  file `.keras` yang dihasilkan adalah model Keras standar dan dapat dimuat dashboard dengan
  `load_model(compile=False)` tanpa kelas kustom.
- Hasil evaluasi 101 data uji tiap artefak disimpan ke `live_models_meta.json`.

## Artefak Tidak Ditimpa
Notebook menulis 5 artefak + `live_models_meta.json` ke folder output terpisah
(`/content/live_artifacts`), lalu mengunggahnya ke folder Drive publik dashboard
(`https://drive.google.com/drive/folders/1Wyah2ugGKDyeGPM21rt1wQKdQctmua5Y?usp=drive_link`). Tiga file legacy (`svm_best.joblib`, `cnn_best.keras`,
`cnn_norm_stats.npz`, `tl_best.keras`, `training_histories.json`, `pca_2d_coords.npz`,
`test_predictions_cache.json`) tidak pernah ditulis ke folder output, sehingga tidak tertimpa.

## Cara Menjalankan
1. Buka notebook di Google Colab, pilih runtime **GPU** (T4 cukup).
2. Jalankan sel dari atas: clone repo `SaKaSe2/dashboard_ml`, mount Google Drive (penyimpanan
   output), lalu sinkronkan dataset dari folder Drive publik (atau salin sendiri ke
   `/content/dataset_shuttlecock`).
   - **Catatan:** Drive yang di-mount (`/content/drive`) dipakai untuk menyimpan salinan hasil,
     sedangkan dataset diunduh dari folder publik yang sama dengan dashboard.
3. Jalankan sel pelatihan kelima artefak. Perkiraan waktu di GPU T4: beberapa menit untuk SVM/CNN,
   ~15–30 menit untuk VGG16 + LoRA (backbone VGG16 relatif berat).
4. Jalankan sel unggah ke Drive (`upload_models_to_drive_colab(OUTPUT_DIR)`); sel ini memerlukan
   persetujuan akun Google sekali. Alternatif: unduh `live_artifacts.zip` lalu pindahkan manual
   ke folder Drive model.
5. Di dashboard, klik **Sinkronkan Model Drive** di halaman Live Testing (atau salin file ke
   `Dashboard/saved_models/`). Sidebar akan menampilkan status `8/8` bila seluruh varian siap.

## Catatan Reproduksi Angka
Angka benchmark LoRA di dashboard (`metrics_data.py`) tetap memakai angka dokumen eksperimen
(`legacy`). Akurasi artefak hasil pelatihan ulang di Colab dicatat jujur di
`live_models_meta.json` dan bisa sedikit berbeda dari angka dokumen karena:
- protokol validasi internal berbeda dari run dokumen,
- inisialisasi/versi library TensorFlow di Colab dapat berbeda,
- varian CNN+LoRA di notebook memakai adapter rank 8 pada seluruh lapisan Conv2D/Dense
  (jumlah parameter adapter sedikit berbeda dari angka 75.873 pada dokumen).
