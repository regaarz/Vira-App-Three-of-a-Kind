"""
Latih classifier ML ringan (Logistic Regression) dari fitur yang sudah dihasilkan
calibrate_thresholds.py, sebagai alternatif dari aturan threshold manual (OR rule)
di classify_from_cv().

KENAPA COBA INI
----------------
Aturan OR manual (redness > rt OR spot_count >= sc OR spot_area > sa) itu kaku --
tiap fitur dicek sendiri-sendiri lalu di-OR, tidak bisa menangkap interaksi
("redness sedang + spot lumayan banyak = lebih meyakinkan daripada masing-masing
sendirian"). Logistic Regression bisa belajar bobot & interaksi linear itu dari
data, jadi berpotensi (TIDAK DIJAMIN) sedikit lebih baik dari Youden's J terbaik
hasil threshold search manual sebelumnya. Karena fitur dasarnya (redness_percent,
white_spot_count, white_spot_area_pct) sama-sama berasal dari HSV thresholding
sederhana, JANGAN berharap lompatan besar -- kalau fiturnya sendiri lemah, model
apapun di atasnya ikut terbatas ("garbage in, garbage out").

CARA PAKAI
----------
1. Pastikan sudah pernah jalankan calibrate_thresholds.py sehingga ada file
   calibration_results.csv di folder ini (berisi kolom label, redness_percent,
   white_spot_count, white_spot_area_pct, relative_pale_area_pct).
2. Jalankan:
       python train_ml_classifier.py --csv calibration_results.csv

Script ini akan:
- Melakukan 5-fold stratified cross-validation (bukan cuma 1x split train/test)
  supaya estimasi performa lebih stabil, apalagi dataset ukurannya ratusan foto,
  bukan ribuan -- 1x split gampang kebetulan bagus/jelek.
- Melaporkan sensitivity/specificity/accuracy/Youden's J rata-rata dari CV, plus
  ROC-AUC (ukuran seberapa baik model memisahkan kelas di semua kemungkinan
  threshold, bukan cuma 1 titik).
- Mencari threshold probabilitas terbaik (bukan asal 0.5) berdasarkan prediksi
  out-of-fold, biar tetap fair (tidak bocor ke data yang dipakai cari threshold).
- Melatih model final di SEMUA data, simpan ke throat_ml_model.joblib, dan
  generate ml_verdict.py -- modul kecil siap pakai yang tinggal di-import ke
  nyoba.py untuk dapat verdict dari model ini.
"""

import argparse
import csv as csv_module

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

FEATURE_COLUMNS = ["redness_percent", "white_spot_count", "white_spot_area_pct"]


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv_module.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"File {path} kosong atau tidak ditemukan datanya.")
    X = np.array([[float(row[col]) for col in FEATURE_COLUMNS] for row in rows])
    y = np.array([int(row["label"]) for row in rows])
    return X, y


def evaluate_at_threshold(y_true, y_proba, threshold):
    pred = y_proba >= threshold
    actual = y_true == 1
    tp = int(np.sum(pred & actual))
    fp = int(np.sum(pred & ~actual))
    tn = int(np.sum(~pred & ~actual))
    fn = int(np.sum(~pred & actual))
    n_pos = tp + fn
    n_neg = tn + fp
    sensitivity = tp / n_pos if n_pos else 0.0
    specificity = tn / n_neg if n_neg else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    youden_j = sensitivity + specificity - 1
    return {
        "sensitivity": sensitivity, "specificity": specificity,
        "accuracy": accuracy, "youden_j": youden_j,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def find_best_threshold(y_true, y_proba, n_candidates=200):
    candidates = np.linspace(0.0, 1.0, n_candidates)
    best = None
    for c in candidates:
        metrics = evaluate_at_threshold(y_true, y_proba, c)
        if best is None or metrics["youden_j"] > best[1]["youden_j"]:
            best = (c, metrics)
    return best  # (threshold, metrics_dict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default="calibration_results.csv")
    parser.add_argument("--out-model", default="throat_ml_model.joblib")
    parser.add_argument("--out-module", default="ml_verdict.py")
    args = parser.parse_args()

    X, y = load_csv(args.csv)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    print(f"Data: {len(y)} foto ({n_pos} iya, {n_neg} tidak). Fitur: {FEATURE_COLUMNS}\n")

    # Pipeline: standardisasi fitur (redness_percent, white_spot_count, white_spot_area_pct
    # skalanya beda jauh -> LogisticRegression butuh distandarisasi biar bobotnya adil)
    # lalu Logistic Regression. class_weight='balanced' karena kelas iya/tidak belum tentu
    # 50:50 persis.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)
    )

    # 5-fold cross-validation: tiap foto diprediksi hanya oleh model yang TIDAK dilatih
    # pakai foto itu sendiri -> estimasi performa yang fair, tidak overfitting ke data latih.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_proba_oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    auc = roc_auc_score(y, y_proba_oof)
    print(f"ROC-AUC (cross-validated): {auc:.3f}  (0.5 = sama kayak nebak asal, 1.0 = sempurna)\n")

    threshold, metrics_at_best = find_best_threshold(y, y_proba_oof)
    print(f"Threshold probabilitas terbaik (dicari dari prediksi out-of-fold): {threshold:.3f}")
    print(f"  sensitivity={metrics_at_best['sensitivity']:.2f}  specificity={metrics_at_best['specificity']:.2f}  "
          f"accuracy={metrics_at_best['accuracy']:.2f}  youden_j={metrics_at_best['youden_j']:.2f}")
    print(f"  TP={metrics_at_best['tp']} FP={metrics_at_best['fp']} "
          f"TN={metrics_at_best['tn']} FN={metrics_at_best['fn']}")

    metrics_050 = evaluate_at_threshold(y, y_proba_oof, 0.5)
    print(f"\n(Pembanding, threshold default 0.5: sensitivity={metrics_050['sensitivity']:.2f} "
          f"specificity={metrics_050['specificity']:.2f} accuracy={metrics_050['accuracy']:.2f} "
          f"youden_j={metrics_050['youden_j']:.2f})")

    # Latih model final di SEMUA data (bukan cuma 1 fold) untuk dipakai di produksi.
    # Evaluasi di atas (cross-validated) tetap yang dipakai buat menilai seberapa bagus
    # model ini -- bukan performa di data yang sama dipakai buat melatihnya.
    model.fit(X, y)
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURE_COLUMNS}, args.out_model)
    print(f"\nModel final (dilatih di semua data) disimpan ke: {args.out_model}")

    coefs = model.named_steps["logisticregression"].coef_[0]
    print("\nBobot fitur (setelah standardisasi -- tanda menunjukkan arah pengaruh,")
    print("besarnya menunjukkan seberapa kuat pengaruh fitur itu ke prediksi 'iya'):")
    for name, coef in zip(FEATURE_COLUMNS, coefs):
        arah = "menaikkan" if coef > 0 else "menurunkan"
        print(f"  {name}: {coef:+.3f}  ({arah} kemungkinan 'iya')")

    module_code = f'''"""
Auto-generated oleh train_ml_classifier.py -- JANGAN diedit manual, jalankan ulang
train_ml_classifier.py kalau mau update model (misal ada data baru).

Cara pakai di nyoba.py:

    from ml_verdict import predict_ml_verdict
    indicated, probability = predict_ml_verdict(cv_result)
"""

import joblib

_bundle = joblib.load("{args.out_model}")
_model = _bundle["model"]
_threshold = _bundle["threshold"]
_features = _bundle["features"]


def predict_ml_verdict(cv_result: dict):
    """Return (indicated: bool, probability: float) dari model ML, berdasarkan
    fitur yang sama dipakai calibrate_thresholds.py: {{FEATURE_COLUMNS}}.
    Threshold probabilitas ({{args.out_model_threshold}}) sudah dioptimalkan lewat
    cross-validation di train_ml_classifier.py, cari yang memaksimalkan Youden's J."""
    x = [[cv_result[f] for f in _features]]
    probability = _model.predict_proba(x)[0][1]
    indicated = probability >= _threshold
    return bool(indicated), float(probability)
'''
    # (kecil catatan: dua placeholder di atas diisi manual di bawah biar nggak
    # tertukar sama f-string bertingkat)
    module_code = module_code.replace("{FEATURE_COLUMNS}", str(FEATURE_COLUMNS))
    module_code = module_code.replace("{args.out_model_threshold}", f"{threshold:.3f}")

    with open(args.out_module, "w") as f:
        f.write(module_code)
    print(f"Modul siap pakai disimpan ke: {args.out_module}")
    print(f"\nTinggal di nyoba.py: from ml_verdict import predict_ml_verdict")
    print(f"lalu panggil predict_ml_verdict(cv_result) buat dapat (indicated, probability).")


if __name__ == "__main__":
    main()