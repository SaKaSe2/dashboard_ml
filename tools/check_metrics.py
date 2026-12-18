"""Verifikasi konsistensi internal Dashboard/metrics_data.py.

Skrip ini menghitung ulang akurasi dan metrik makro langsung dari
`CONFUSION_MATRICES`, lalu membandingkannya dengan `BENCHMARK_SUMMARY` serta
tabel per pendekatan (Klasik/DL/TL). Tujuannya mencegah angka di dashboard
menyimpang dari data mentahnya saat tabel diperbarui manual.

Jalankan dari folder Dashboard:

    python tools/check_metrics.py

Keluar dengan kode 1 bila ada ketidakkonsistenan.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Izinkan impor metrics_data saat skrip dijalankan dari mana pun.
DASHBOARD_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DASHBOARD_DIR))

import metrics_data as md  # noqa: E402

TOL = 1e-4


def macro_scores(cm):
    """Hitung (accuracy, macro precision, macro recall, macro F1) dari satu confusion matrix."""
    n = len(cm)
    total = sum(sum(row) for row in cm)
    accuracy = sum(cm[i][i] for i in range(n)) / total
    precisions, recalls, f1s = [], [], []
    for i in range(n):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return accuracy, sum(precisions) / n, sum(recalls) / n, sum(f1s) / n


def main():
    failures = []
    checks = 0

    def check(name, ok, detail=""):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(f"{name}: {detail}")
            print(f"  FAIL  {name} -> {detail}")

    # --- 1. Setiap confusion matrix harus berisi 101 citra uji dengan support kelas yang benar ---
    expected_support = [md.EDA_SUMMARY["test_dist"][label] for label in md.CM_LABELS]
    for approach, per_dataset in md.CONFUSION_MATRICES.items():
        for dataset, info in per_dataset.items():
            cm = info["matrix"]
            total = sum(sum(row) for row in cm)
            check(
                f"CM {approach}/{dataset} total",
                total == md.EDA_SUMMARY["test_count"],
                f"total {total} != {md.EDA_SUMMARY['test_count']}",
            )
            row_sums = [sum(row) for row in cm]
            check(
                f"CM {approach}/{dataset} support aktual",
                row_sums == expected_support,
                f"baris {row_sums} != {expected_support}",
            )

    # --- 2. Metrik benchmark harus sama dengan hasil hitung ulang dari confusion matrix ---
    benchmark = {(row["Pendekatan"], row["Dataset"]): row for row in md.BENCHMARK_SUMMARY}
    for approach, per_dataset in md.CONFUSION_MATRICES.items():
        for dataset, info in per_dataset.items():
            row = benchmark.get((approach, dataset))
            if row is None:
                check(f"Benchmark {approach}/{dataset}", False, "baris tidak ditemukan")
                continue
            accuracy, precision, recall, f1 = macro_scores(info["matrix"])
            check(
                f"Benchmark {approach}/{dataset} accuracy",
                abs(accuracy - row["Accuracy"]) <= TOL,
                f"{accuracy:.4f} != {row['Accuracy']:.4f}",
            )
            check(
                f"Benchmark {approach}/{dataset} precision",
                abs(precision - row["Precision (macro)"]) <= TOL,
                f"{precision:.4f} != {row['Precision (macro)']:.4f}",
            )
            check(
                f"Benchmark {approach}/{dataset} recall",
                abs(recall - row["Recall (macro)"]) <= TOL,
                f"{recall:.4f} != {row['Recall (macro)']:.4f}",
            )
            check(
                f"Benchmark {approach}/{dataset} F1",
                abs(f1 - row["F1 (macro)"]) <= TOL,
                f"{f1:.4f} != {row['F1 (macro)']:.4f}",
            )

    # --- 3. Baris terbaik tiap tabel pendekatan harus cocok dengan benchmark ---
    table_specs = [
        ("Klasik (SVM)", md.KLASIK_TABLES),
        ("Deep Learning (CNN)", md.DL_TABLES),
        ("Transfer Learning", md.TL_TABLES),
    ]
    for approach, tables in table_specs:
        for dataset, rows in tables.items():
            row = benchmark.get((approach, dataset))
            if row is None or not rows:
                check(f"Tabel {approach}/{dataset}", False, "data benchmark/tabel kosong")
                continue
            best = max(rows, key=lambda item: item["Accuracy"])
            check(
                f"Tabel {approach}/{dataset} akurasi terbaik",
                abs(best["Accuracy"] - row["Accuracy"]) <= TOL,
                f"tabel {best['Accuracy']:.4f} != benchmark {row['Accuracy']:.4f}",
            )

    # --- 4. Ringkasan EDA harus konsisten secara aritmetika ---
    eda = md.EDA_SUMMARY
    check(
        "EDA total citra",
        sum(eda["classes_count"].values()) == eda["total_images"],
        f"{sum(eda['classes_count'].values())} != {eda['total_images']}",
    )
    check(
        "EDA split train+test",
        eda["train_count"] + eda["test_count"] == eda["total_images"],
        f"{eda['train_count'] + eda['test_count']} != {eda['total_images']}",
    )
    for label in md.CLASS_ORDER:
        check(
            f"EDA distribusi {label}",
            eda["train_dist"][label] + eda["test_dist"][label] == eda["classes_count"][label],
            f"{eda['train_dist'][label]} + {eda['test_dist'][label]} != {eda['classes_count'][label]}",
        )
    check(
        "EDA total resolusi",
        sum(item["Jumlah"] for item in eda["top_resolutions"]) == eda["total_images"],
        f"{sum(item['Jumlah'] for item in eda['top_resolutions'])} != {eda['total_images']}",
    )

    # --- 5. Provenans harus menyebut status protokol evaluasi ---
    check(
        "Provenans tersedia",
        bool(md.METRICS_PROVENANCE.get("status")),
        "METRICS_PROVENANCE['status'] kosong",
    )
    check(
        "Provenans LoRA tersedia",
        bool(md.LORA_PROVENANCE.get("status")),
        "LORA_PROVENANCE['status'] kosong",
    )

    # --- 6. Konsistensi data LoRA (CNN+LoRA, TL+LoRA, per-class, dan benchmark) ---
    for ds in ("Original", "Flip", "Rotate"):
        lora_row = benchmark.get(("LoRA", ds))
        check(f"Benchmark LoRA/{ds} ada", lora_row is not None, "baris benchmark LoRA tidak ditemukan")
        cnn_rows = md.LORA_CNN_TABLES.get(ds) or []
        tl_rows = md.LORA_TL_TABLES.get(ds) or []
        check(f"LORA_CNN_TABLES/{ds} ada", len(cnn_rows) > 0, "entri CNN+LoRA kosong")
        check(f"LORA_TL_TABLES/{ds} ada", len(tl_rows) > 0, "entri TL+LoRA kosong")
        if lora_row and cnn_rows and tl_rows:
            best_cnn = max(r["Accuracy"] for r in cnn_rows)
            best_tl = max(r["Accuracy"] for r in tl_rows)
            best_acc = max(best_cnn, best_tl)
            check(
                f"Benchmark LoRA/{ds} cocok terbaik CNN/TL+LoRA",
                abs(best_acc - lora_row["Accuracy"]) <= TOL,
                f"max({best_cnn}, {best_tl}) != {lora_row['Accuracy']}",
            )

    for sub_name, per_ds in md.LORA_PER_CLASS.items():
        for ds, info in per_ds.items():
            rows = info.get("rows", [])
            check(f"LORA_PER_CLASS {sub_name}/{ds} 3 kelas", len(rows) == 3, f"len={len(rows)}")
            tot_tp = sum(r["TP"] for r in rows)
            tot_sup = sum(r["Support"] for r in rows)
            check(
                f"LORA_PER_CLASS {sub_name}/{ds} total support",
                tot_sup == md.EDA_SUMMARY["test_count"],
                f"support {tot_sup} != {md.EDA_SUMMARY['test_count']}",
            )
            acc_calc = tot_tp / tot_sup if tot_sup else 0.0
            check(
                f"LORA_PER_CLASS {sub_name}/{ds} akurasi",
                abs(acc_calc - info["accuracy"]) <= TOL,
                f"{acc_calc:.4f} != {info['accuracy']:.4f}",
            )

    # --- 7. Katalog Live Testing (4 pendekatan x 2 varian = 8 varian) ---
    check(
        "LIVE_TEST_CATALOG 4 pendekatan",
        list(md.LIVE_TEST_CATALOG.keys()) == md.APPROACH_ORDER,
        f"keys={list(md.LIVE_TEST_CATALOG.keys())}",
    )
    seen_ids = set()
    for app_name, items in md.LIVE_TEST_CATALOG.items():
        check(f"Live Testing {app_name} berjumlah 2", len(items) == 2, f"len={len(items)}")
        for item in items:
            vid = item["variant_id"]
            check(f"Live Testing {vid} unik", vid not in seen_ids, "variant_id duplikat")
            seen_ids.add(vid)
            check(
                f"Artefak {item['artifact']} terdaftar di MODEL_ARTIFACT_FILES",
                item["artifact"] in md.MODEL_ARTIFACT_FILES,
                "belum masuk MODEL_ARTIFACT_FILES",
            )
            if item.get("norm_stats"):
                check(
                    f"Norm stats {item['norm_stats']} terdaftar di MODEL_ARTIFACT_FILES",
                    item["norm_stats"] in md.MODEL_ARTIFACT_FILES,
                    "belum masuk MODEL_ARTIFACT_FILES",
                )

    # --- 8. Konsistensi arsip Dashboard/Model/ terhadap metrics_data.py ---
    import csv

    model_root = DASHBOARD_DIR / "Model"
    csv_checks = [
        (model_root / "klasik" / "eksperimen", md.KLASIK_TABLES),
        (model_root / "deep_learning" / "eksperimen", md.DL_TABLES),
        (model_root / "transfer_learning" / "eksperimen", md.TL_TABLES),
    ]
    for base_dir, tables in csv_checks:
        for ds, expected_rows in tables.items():
            csv_path = base_dir / ds.lower() / "metrik.csv"
            check(f"Arsip CSV {csv_path.relative_to(DASHBOARD_DIR)} ada", csv_path.exists(), "file tidak ditemukan")
            if csv_path.exists():
                with csv_path.open("r", encoding="utf-8", newline="") as f:
                    parsed = list(csv.DictReader(f))
                check(
                    f"Arsip CSV {csv_path.relative_to(DASHBOARD_DIR)} jumlah baris",
                    len(parsed) == len(expected_rows),
                    f"{len(parsed)} != {len(expected_rows)}",
                )
                for idx_r, (r_csv, r_exp) in enumerate(zip(parsed, expected_rows)):
                    acc_csv = float(r_csv["Accuracy"])
                    check(
                        f"Arsip CSV {csv_path.relative_to(DASHBOARD_DIR)} baris {idx_r+1} Accuracy",
                        abs(acc_csv - r_exp["Accuracy"]) <= TOL,
                        f"{acc_csv} != {r_exp['Accuracy']}",
                    )

    for sub_dir, lora_tbl in [("cnn_lora", md.LORA_CNN_TABLES), ("tl_lora", md.LORA_TL_TABLES)]:
        for ds, exp_rows in lora_tbl.items():
            csv_path = model_root / "lora" / "eksperimen" / sub_dir / ds.lower() / "metrik.csv"
            check(f"Arsip CSV {csv_path.relative_to(DASHBOARD_DIR)} ada", csv_path.exists(), "file tidak ditemukan")
            if csv_path.exists():
                with csv_path.open("r", encoding="utf-8", newline="") as f:
                    parsed = list(csv.DictReader(f))
                check(f"Arsip CSV {sub_dir}/{ds} jumlah baris", len(parsed) == len(exp_rows), f"{len(parsed)} != {len(exp_rows)}")
                for idx_r, (r_csv, r_exp) in enumerate(zip(parsed, exp_rows)):
                    acc_csv = float(r_csv["Accuracy"])
                    check(
                        f"Arsip CSV {sub_dir}/{ds} baris {idx_r+1} Accuracy",
                        abs(acc_csv - r_exp["Accuracy"]) <= TOL,
                        f"{acc_csv} != {r_exp['Accuracy']}",
                    )

    print(f"\n{checks} pemeriksaan dijalankan, {len(failures)} gagal.")
    if failures:
        print("\nRincian kegagalan:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("Semua metrik konsisten dengan confusion matrix dan ringkasan EDA.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
