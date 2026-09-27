"""
Kalibrasi ambang (threshold) untuk classify_from_cv() di nyoba.py, berbasis data
nyata — bukan tebakan.

CARA PAKAI
----------
1. Siapkan dataset foto tenggorokan yang sudah dilabel manual (misal oleh dokter/
   berdasarkan diagnosis yang sudah ada), dikelompokkan ke 2 folder:

       dataset/
           iya/     <- foto yang memang pharyngitis (viral/bakterial/dll)
           tidak/   <- foto yang memang normal/bukan pharyngitis

   Minimal idealnya belasan-puluhan foto per kelompok. Makin sedikit datanya,
   makin gampang threshold yang ditemukan "overfit" ke sampel itu doang.

2. Jalankan:
       python calibrate_thresholds.py --dataset dataset/

3. Script ini akan:
   a. Menjalankan analyze_throat_cv() ke SEMUA foto, catat redness_percent,
      white_spot_count, white_spot_area_pct per foto -> disimpan ke
      calibration_results.csv (biar bisa kamu cek manual di Excel/Sheets juga).
   b. Untuk tiap metrik, cari cutoff yang memaksimalkan Youden's J
      (= sensitivity + specificity - 1) lewat grid search sederhana.
      Youden's J dipakai (bukan akurasi mentah) karena tahan terhadap
      dataset yang jumlah 'indicated' vs 'normal'-nya tidak seimbang.
   c. Mencoba kombinasi ambang redness + bercak putih (aturan OR, sama seperti
      classify_from_cv sekarang) dan melaporkan kombinasi dengan performa terbaik.

CATATAN PENTING
---------------
- Ini murni threshold-search di data yang SAMA yang dipakai buat evaluasi -> hasil
  cenderung terlalu optimis (overfitting), apalagi kalau datasetnya kecil. Kalau
  memungkinkan, pisahkan sebagian data untuk validasi (tidak ikut proses pencarian
  threshold), baru cek performa aturan final di situ.
- Script ini TIDAK memakai relative_pale_area_pct (layer pucat-relatif) karena
  sudah terbukti tidak diskriminatif di eksperimen sebelumnya -- tapi kalau mau
  dicoba ulang dengan data lebih banyak, tinggal tambahkan ke METRICS di bawah.
- redness_mean_saturation & redness_weighted_score: metrik EKSPERIMENTAL baru
  (lihat detect_redness_intensity() di throat_cv_detector.py). redness_percent
  (luas area lolos cutoff biner) terbukti lemah (youden_j~0.08-0.09) karena
  jaringan mulut/tenggorokan memang merah muda secara alami -- dua metrik baru
  ini kontinu, mengukur INTENSITAS/kepekatan merah, bukan luas area, dengan
  harapan lebih diskriminatif. Ditambahkan ke METRICS di bawah supaya ikut
  diuji lewat single-feature Youden's J, dibandingkan ke redness_percent.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from throat_cv_detector import analyze_throat_cv

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Metrik yang mau dikalibrasi satu-satu. "higher_is_indicated=True" berarti
# semakin tinggi nilainya, semakin dianggap 'terindikasi' (jadi rule-nya value > cutoff).
METRICS = [
    ("redness_percent", True),
    ("redness_mean_saturation", True),
    ("redness_weighted_score", True),
    ("white_spot_count", True),
    ("white_spot_area_pct", True),
]


def load_dataset(dataset_dir: Path):
    rows = []
    for label, subfolder in [(1, "iya"), (0, "tidak")]:
        folder = dataset_dir / subfolder
        if not folder.exists():
            raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                rows.append((f, label))
    if not rows:
        raise ValueError(f"Tidak ada gambar ditemukan di {dataset_dir}/iya atau /tidak")
    return rows


def run_detector_on_dataset(rows, roi_shrink_ratio: float = 0.08):
    results = []
    for path, label in rows:
        print(f"  Memproses {path.name} ...")
        img = Image.open(path)
        cv_result = analyze_throat_cv(img, roi_shrink_ratio=roi_shrink_ratio)
        results.append({
            "filename": path.name,
            "label": label,  # 1 = indicated (ground truth), 0 = normal
            "redness_percent": cv_result["redness_percent"],
            "redness_mean_saturation": cv_result["redness_mean_saturation"],
            "redness_weighted_score": cv_result["redness_weighted_score"],
            "white_spot_count": cv_result["white_spot_count"],
            "white_spot_area_pct": cv_result["white_spot_area_pct"],
            "relative_pale_area_pct": cv_result["relative_pale_area_pct"],
        })
    return results


def save_csv(results, out_path: Path):
    fieldnames = list(results[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nHasil mentah tersimpan di: {out_path}")


def evaluate_rule(results, predict_fn):
    """predict_fn(row) -> True/False (diprediksi 'indicated' atau tidak).
    Return dict metrik: sensitivity, specificity, accuracy, youden_j, n_pos, n_neg."""
    tp = fp = tn = fn = 0
    for row in results:
        pred = predict_fn(row)
        actual = row["label"] == 1
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1

    n_pos = tp + fn
    n_neg = tn + fp
    sensitivity = tp / n_pos if n_pos else 0.0   # recall utk kelas 'indicated'
    specificity = tn / n_neg if n_neg else 0.0   # recall utk kelas 'normal'
    accuracy = (tp + tn) / len(results) if results else 0.0
    youden_j = sensitivity + specificity - 1

    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "accuracy": accuracy,
        "youden_j": youden_j,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def find_best_single_threshold(results, metric_key: str):
    """Grid search cutoff untuk satu metrik, cari yang memaksimalkan Youden's J."""
    candidate_values = sorted(set(row[metric_key] for row in results))
    # coba cutoff di titik tengah tiap pasangan nilai berurutan (standar utk cari
    # decision boundary dari data kontinu/diskrit)
    candidates = []
    for i in range(len(candidate_values) - 1):
        candidates.append((candidate_values[i] + candidate_values[i + 1]) / 2)
    if not candidates:
        candidates = [candidate_values[0]] if candidate_values else [0]

    best = None
    for cutoff in candidates:
        metrics = evaluate_rule(results, lambda row, c=cutoff: row[metric_key] > c)
        if best is None or metrics["youden_j"] > best[1]["youden_j"]:
            best = (cutoff, metrics)
    return best  # (cutoff, metrics_dict)


def find_best_combined_rule(results, n_candidates: int = 25):
    """Grid search kombinasi 3 ambang sekaligus (aturan OR, seperti classify_from_cv),
    cari kombinasi dengan Youden's J terbaik.

    Versi ini divektorisasi pakai numpy dan membatasi jumlah kandidat cutoff per
    metrik ke `n_candidates` titik (diambil dari quantile data, bukan semua nilai
    unik) -- kalau pakai semua nilai unik di dataset besar (ratusan foto), jumlah
    kombinasi bisa meledak (ratusan^3) dan brute-force Python murni jadi sangat
    lambat / terasa macet. n_candidates=25 sudah cukup halus untuk cari cutoff
    yang bagus tanpa exploding runtime.

    CATATAN: fungsi ini masih pakai redness_percent (bukan metrik intensitas baru)
    untuk komponen redness -- lihat hasil single-feature dulu di METRICS. Kalau
    redness_mean_saturation / redness_weighted_score terbukti jauh lebih
    diskriminatif daripada redness_percent, ganti baris `redness = ...` di bawah
    supaya kombinasi ikut pakai metrik yang menang.
    """
    redness = np.array([r["redness_percent"] for r in results], dtype=float)
    spot_count = np.array([r["white_spot_count"] for r in results], dtype=float)
    spot_area = np.array([r["white_spot_area_pct"] for r in results], dtype=float)
    labels = np.array([r["label"] for r in results]) == 1

    def candidates_for(values):
        uniq = np.unique(values)
        if len(uniq) <= n_candidates:
            cand = uniq
        else:
            qs = np.linspace(0, 100, n_candidates)
            cand = np.unique(np.percentile(uniq, qs))
        # tambahkan cutoff di atas nilai maksimum -> opsi "kriteria ini dimatikan"
        return np.append(cand, uniq.max() + 1)

    rt_candidates = candidates_for(redness)
    sc_candidates = candidates_for(spot_count)
    sa_candidates = candidates_for(spot_area)

    # precompute matriks boolean per metrik sekali saja: shape (n_kandidat, n_foto)
    red_bool = redness[None, :] > rt_candidates[:, None]
    sc_bool = spot_count[None, :] >= sc_candidates[:, None]
    sa_bool = spot_area[None, :] > sa_candidates[:, None]

    n = len(labels)
    n_pos = int(labels.sum())
    n_neg = n - n_pos

    best = None
    for i, rt in enumerate(rt_candidates):
        partial = red_bool[i]
        for j, sc in enumerate(sc_candidates):
            partial_rs = partial | sc_bool[j]
            for k, sa in enumerate(sa_candidates):
                pred = partial_rs | sa_bool[k]
                tp = int(np.sum(pred & labels))
                fp = int(np.sum(pred & ~labels))
                tn = int(np.sum(~pred & ~labels))
                fn = int(np.sum(~pred & labels))
                sensitivity = tp / n_pos if n_pos else 0.0
                specificity = tn / n_neg if n_neg else 0.0
                accuracy = (tp + tn) / n if n else 0.0
                youden_j = sensitivity + specificity - 1
                if best is None or youden_j > best[0]["youden_j"]:
                    metrics = {
                        "sensitivity": sensitivity, "specificity": specificity,
                        "accuracy": accuracy, "youden_j": youden_j,
                        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    }
                    best = (metrics, float(rt), float(sc), float(sa))
    return best  # (metrics_dict, redness_threshold, spot_count_threshold, spot_area_threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Folder berisi subfolder iya/ dan tidak/")
    parser.add_argument("--out-csv", default="calibration_results.csv")
    parser.add_argument("--roi-shrink", type=float, default=0.2,
                         help="Rasio shrink ROI (lihat get_roi_mask() di throat_cv_detector.py). "
                              "Default 0.2, berdasarkan hasil kalibrasi di 268 foto (plateau terbaik "
                              "0.2-0.25, youden_j kombinasi=0.36). Ganti kalau mau uji ulang nilai lain.")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    rows = load_dataset(dataset_dir)
    print(f"Ditemukan {len(rows)} foto ({sum(1 for _, l in rows if l == 1)} iya, "
          f"{sum(1 for _, l in rows if l == 0)} tidak).\n")

    results = run_detector_on_dataset(rows, roi_shrink_ratio=args.roi_shrink)
    print(f"\n(ROI shrink_ratio yang dipakai: {args.roi_shrink})")
    save_csv(results, Path(args.out_csv))

    print("\n=== Threshold terbaik per metrik (single-feature, maksimalkan Youden's J) ===")
    single_best = {}
    for metric_key, _ in METRICS:
        cutoff, metrics = find_best_single_threshold(results, metric_key)
        single_best[metric_key] = cutoff
        print(f"\n[{metric_key}] cutoff terbaik: > {cutoff:.4f}")
        print(f"  sensitivity={metrics['sensitivity']:.2f}  specificity={metrics['specificity']:.2f}  "
              f"accuracy={metrics['accuracy']:.2f}  youden_j={metrics['youden_j']:.2f}")
        print(f"  TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")

    print("\n=== Mencari kombinasi terbaik (redness OR spot_count OR spot_area) ===")
    best_metrics, rt, sc, sa = find_best_combined_rule(results)
    print(f"\nKombinasi terbaik ditemukan:")
    print(f"  REDNESS_THRESHOLD_PERCENT   = {rt:.2f}")
    print(f"  SPOT_COUNT_THRESHOLD        = {sc:.2f}  (dibulatkan ke atas jadi integer saat dipakai)")
    print(f"  SPOT_AREA_THRESHOLD_PERCENT = {sa:.2f}")
    print(f"  -> sensitivity={best_metrics['sensitivity']:.2f}  specificity={best_metrics['specificity']:.2f}  "
          f"accuracy={best_metrics['accuracy']:.2f}  youden_j={best_metrics['youden_j']:.2f}")
    print(f"  TP={best_metrics['tp']} FP={best_metrics['fp']} TN={best_metrics['tn']} FN={best_metrics['fn']}")

    print("\nIngat: angka di atas diukur di data yang SAMA dipakai buat mencari threshold-nya.")
    print("Kalau ada foto yang belum pernah dipakai buat kalibrasi, jalankan rule final ini ke")
    print("situ dulu sebelum yakin angkanya representatif buat data baru.")
    


if __name__ == "__main__":
    main()