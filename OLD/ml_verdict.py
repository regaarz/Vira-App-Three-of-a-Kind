"""
Auto-generated oleh train_ml_classifier.py -- JANGAN diedit manual, jalankan ulang
train_ml_classifier.py kalau mau update model (misal ada data baru).

Cara pakai di nyoba.py:

    from ml_verdict import predict_ml_verdict
    indicated, probability = predict_ml_verdict(cv_result)
"""

import joblib

_bundle = joblib.load("throat_ml_model.joblib")
_model = _bundle["model"]
_threshold = _bundle["threshold"]
_features = _bundle["features"]


def predict_ml_verdict(cv_result: dict):
    """Return (indicated: bool, probability: float) dari model ML, berdasarkan
    fitur yang sama dipakai calibrate_thresholds.py: ['redness_percent', 'white_spot_count', 'white_spot_area_pct'].
    Threshold probabilitas (0.462) sudah dioptimalkan lewat
    cross-validation di train_ml_classifier.py, cari yang memaksimalkan Youden's J."""
    x = [[cv_result[f] for f in _features]]
    probability = _model.predict_proba(x)[0][1]
    indicated = probability >= _threshold
    return bool(indicated), float(probability)
