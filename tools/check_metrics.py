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
