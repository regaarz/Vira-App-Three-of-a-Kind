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

2. Jalankan (proses semua foto dari awal):
       python callibrate.py --dataset dataset/

   ATAU, kalau calibration_results.csv dari run sebelumnya sudah ada dan
   setting-nya sama (ROI & praproses), pakai ulang CSV itu tanpa memproses foto
   lagi (jauh lebih cepat):
       python callibrate.py --from-csv calibration_results.csv

3. Script ini akan:
   a. Menjalankan analyze_throat_cv() ke SEMUA foto, catat semua metrik per
      foto -> disimpan ke calibration_results.csv.
   b. Untuk tiap metrik, cari cutoff yang memaksimalkan Youden's J
      (= sensitivity + specificity - 1) lewat grid search sederhana.
      -> disimpan juga ke single_feature_results.csv
   c. Mencoba kombinasi ambang KEMERAHAN + bercak putih (aturan OR) untuk
      SETIAP varian metrik kemerahan (redness_percent, redness_mean_saturation,
      redness_weighted_score), lalu menampilkan tabel perbandingan.
      -> disimpan ke combined_rule_comparison.csv
      Metrik kemerahan yang ditampilkan detail sebagai "kombinasi utama" diatur
      lewat --combo-redness-metric (default: redness_mean_saturation).

   Semua angka disimpan ke CSV supaya bisa dikutip langsung ke laporan tanpa
   perlu membaca ulang dari screenshot terminal.

CATATAN PENTING
---------------
- Ini murni threshold-search di data yang SAMA yang dipakai buat evaluasi -> hasil
  cenderung terlalu optimis (overfitting), apalagi kalau datasetnya kecil. Memilih
  metrik kemerahan mana yang dipakai di kombinasi berdasarkan hasil di data yang
  sama juga menambah satu lapis optimisme lagi. Kalau memungkinkan, pisahkan
  sebagian data untuk validasi (tidak ikut proses pencarian threshold).
- Script ini TIDAK memakai relative_pale_area_pct (layer pucat-relatif) karena
  sudah terbukti tidak diskriminatif di eksperimen sebelumnya.
- redness_mean_saturation & redness_weighted_score: metrik intensitas kemerahan
  (lihat detect_redness_intensity() di throat_cv_detector.py). Pada run dengan
  ROI 0,2 + praproses, redness_mean_saturation (J=0,28) menjadi fitur tunggal
  terbaik, mengalahkan redness_percent -- itulah alasan default kombinasi kini
  memakai redness_mean_saturation.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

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

# Varian metrik kemerahan yang bisa dipakai sebagai komponen "redness" di aturan
# kombinasi (OR). Semuanya diuji dan dibandingkan dalam satu run.
REDNESS_METRICS = ["redness_percent", "redness_mean_saturation", "redness_weighted_score"]

NUMERIC_FIELDS = [
    "redness_percent", "redness_mean_saturation", "redness_weighted_score",
    "white_spot_count", "white_spot_area_pct", "relative_pale_area_pct",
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


def run_detector_on_dataset(rows, roi_shrink_ratio: float = 0.08,
                            apply_preprocessing: bool = True):
    # import di sini supaya mode --from-csv tetap jalan walau cv2 belum terpasang
    from PIL import Image
    from throat_cv_detector import analyze_throat_cv

    results = []
    for path, label in rows:
        print(f"  Memproses {path.name} ...")
        img = Image.open(path)
        cv_result = analyze_throat_cv(img, roi_shrink_ratio=roi_shrink_ratio,
                                      apply_preprocessing=apply_preprocessing)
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


def load_results_csv(csv_path: Path):
    """Muat ulang calibration_results.csv dari run sebelumnya."""
    results = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [k for k in ["label"] + REDNESS_METRICS + ["white_spot_count", "white_spot_area_pct"]
                   if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"Kolom berikut tidak ada di {csv_path}: {missing}. "
                "CSV ini kemungkinan dari versi script lama -- jalankan ulang pakai --dataset."
            )
        for row in reader:
            row["label"] = int(row["label"])
            for k in NUMERIC_FIELDS:
                if k in row and row[k] != "":
                    row[k] = float(row[k])
            results.append(row)
    if not results:
        raise ValueError(f"CSV kosong: {csv_path}")
    return results


def save_csv(results, out_path: Path, label: str = "Hasil mentah"):
    fieldnames = list(results[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n{label} tersimpan di: {out_path}")


def evaluate_rule(results, predict_fn):
    """predict_fn(row) -> True/False (diprediksi 'indicated' atau tidak).
    Return dict metrik: sensitivity, specificity, accuracy, youden_j, tp, fp, tn, fn."""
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
    # coba cutoff di titik tengah tiap pasangan nilai berurutan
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


def find_best_combined_rule(results, redness_key: str = "redness_mean_saturation",
                            n_candidates: int = 25):
    """Grid search kombinasi 3 ambang sekaligus (aturan OR):

        indicated = (redness_key > rt) OR (white_spot_count >= sc) OR (white_spot_area_pct > sa)

    redness_key menentukan metrik kemerahan mana yang dipakai (default
    redness_mean_saturation -- fitur tunggal terbaik pada run ROI 0,2 + praproses).
    Versi sebelumnya selalu memakai redness_percent.

    Kandidat cutoff per metrik dibatasi ke `n_candidates` titik (quantile data)
    supaya jumlah kombinasi tidak meledak. Tiap metrik juga punya satu kandidat
    "di atas nilai maksimum" = opsi kriteria itu dimatikan, jadi aturan terbaik
    bisa saja ternyata hanya memakai 1 atau 2 kriteria.
    """
    redness = np.array([r[redness_key] for r in results], dtype=float)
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
                        # info kriteria mana yang benar-benar aktif
                        "redness_active": bool(rt <= redness.max()),
                        "spot_count_active": bool(sc <= spot_count.max()),
                        "spot_area_active": bool(sa <= spot_area.max()),
                    }
                    best = (metrics, float(rt), float(sc), float(sa))
    return best  # (metrics_dict, redness_threshold, spot_count_threshold, spot_area_threshold)


def _fmt_threshold(value, active):
    return f"{value:.2f}" if active else "(tidak dipakai)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="Folder berisi subfolder iya/ dan tidak/")
    src.add_argument("--from-csv",
                     help="Pakai ulang calibration_results.csv dari run sebelumnya (tidak memproses foto). "
                          "Pastikan CSV itu dibuat dengan setting ROI & praproses yang sama.")
    parser.add_argument("--out-csv", default="calibration_results.csv")
    parser.add_argument("--roi-shrink", type=float, default=0.2,
                        help="Rasio shrink ROI (lihat get_roi_mask() di throat_cv_detector.py). Default 0.2.")
    parser.add_argument("--no-preprocessing", action="store_true",
                        help="Matikan gray-world white balance + CLAHE (untuk reproduksi baseline lama).")
    parser.add_argument("--combo-redness-metric", default="redness_mean_saturation",
                        choices=REDNESS_METRICS,
                        help="Metrik kemerahan untuk kombinasi utama yang ditampilkan detail. "
                             "Default: redness_mean_saturation.")
    args = parser.parse_args()

    if args.from_csv:
        results = load_results_csv(Path(args.from_csv))
        n_pos = sum(1 for r in results if r["label"] == 1)
        print(f"Memuat {len(results)} baris dari {args.from_csv} "
              f"({n_pos} iya, {len(results) - n_pos} tidak).")
        print("(Setting ROI/praproses mengikuti run yang menghasilkan CSV tersebut -- "
              "--roi-shrink/--no-preprocessing diabaikan.)")
    else:
        dataset_dir = Path(args.dataset)
        rows = load_dataset(dataset_dir)
        print(f"Ditemukan {len(rows)} foto ({sum(1 for _, l in rows if l == 1)} iya, "
              f"{sum(1 for _, l in rows if l == 0)} tidak).\n")
        apply_pre = not args.no_preprocessing
        results = run_detector_on_dataset(rows, roi_shrink_ratio=args.roi_shrink,
                                          apply_preprocessing=apply_pre)
        print(f"\n(ROI shrink_ratio: {args.roi_shrink} | praproses: {'ON' if apply_pre else 'OFF'})")
        save_csv(results, Path(args.out_csv))

    # ------------------------------------------------------------------ single
    print("\n=== Threshold terbaik per metrik (single-feature, maksimalkan Youden's J) ===")
    single_rows = []
    for metric_key, _ in METRICS:
        cutoff, metrics = find_best_single_threshold(results, metric_key)
        print(f"\n[{metric_key}] cutoff terbaik: > {cutoff:.4f}")
        print(f"  sensitivity={metrics['sensitivity']:.2f}  specificity={metrics['specificity']:.2f}  "
              f"accuracy={metrics['accuracy']:.2f}  youden_j={metrics['youden_j']:.2f}")
        print(f"  TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")
        single_rows.append({"metric": metric_key, "cutoff": round(cutoff, 4),
                            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}})
    save_csv(single_rows, Path("single_feature_results.csv"), label="Hasil single-feature")

    # ---------------------------------------------------------------- combined
    print("\n=== Kombinasi (redness OR spot_count OR spot_area) untuk tiap metrik kemerahan ===")
    combo = {}
    combo_rows = []
    for rkey in REDNESS_METRICS:
        m, rt, sc, sa = find_best_combined_rule(results, redness_key=rkey)
        combo[rkey] = (m, rt, sc, sa)
        combo_rows.append({
            "redness_metric": rkey,
            "redness_threshold": round(rt, 4) if m["redness_active"] else "",
            "spot_count_threshold": round(sc, 4) if m["spot_count_active"] else "",
            "spot_area_threshold": round(sa, 4) if m["spot_area_active"] else "",
            "sensitivity": round(m["sensitivity"], 4), "specificity": round(m["specificity"], 4),
            "accuracy": round(m["accuracy"], 4), "youden_j": round(m["youden_j"], 4),
            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
        })

    print(f"\n  {'metrik kemerahan':<26}{'Se':>6}{'Sp':>6}{'Acc':>6}{'J':>7}   TP  FP  TN  FN")
    for rkey in REDNESS_METRICS:
        m = combo[rkey][0]
        mark = "  <- utama" if rkey == args.combo_redness_metric else ""
        print(f"  {rkey:<26}{m['sensitivity']:>6.2f}{m['specificity']:>6.2f}{m['accuracy']:>6.2f}"
              f"{m['youden_j']:>7.2f}  {m['tp']:>3} {m['fp']:>3} {m['tn']:>3} {m['fn']:>3}{mark}")
    save_csv(combo_rows, Path("combined_rule_comparison.csv"), label="Perbandingan kombinasi")

    best_metrics, rt, sc, sa = combo[args.combo_redness_metric]
    print(f"\nKombinasi utama (kemerahan = {args.combo_redness_metric}):")
    print(f"  REDNESS_THRESHOLD           = {_fmt_threshold(rt, best_metrics['redness_active'])}"
          f"  [{args.combo_redness_metric}]")
    print(f"  SPOT_COUNT_THRESHOLD        = {_fmt_threshold(sc, best_metrics['spot_count_active'])}"
          f"  (dibulatkan ke atas jadi integer saat dipakai)")
    print(f"  SPOT_AREA_THRESHOLD_PERCENT = {_fmt_threshold(sa, best_metrics['spot_area_active'])}")
    print(f"  -> sensitivity={best_metrics['sensitivity']:.2f}  specificity={best_metrics['specificity']:.2f}  "
          f"accuracy={best_metrics['accuracy']:.2f}  youden_j={best_metrics['youden_j']:.2f}")
    print(f"  TP={best_metrics['tp']} FP={best_metrics['fp']} TN={best_metrics['tn']} FN={best_metrics['fn']}")

    if not best_metrics["redness_active"]:
        print("\n  CATATAN: grid search memilih untuk MEMATIKAN kriteria kemerahan -- artinya menambahkan")
        print("  kemerahan ke aturan OR tidak menaikkan J di data ini.")

    print("\nIngat: angka di atas diukur di data yang SAMA dipakai buat mencari threshold-nya")
    print("(dan memilih metrik kemerahan-nya). Kalau ada foto yang belum pernah dipakai buat")
    print("kalibrasi, jalankan rule final ini ke situ dulu sebelum yakin angkanya representatif.")


if __name__ == "__main__":
    main()