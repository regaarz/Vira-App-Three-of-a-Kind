import cv2
import numpy as np
from PIL import Image

RED_RANGE_1 = (np.array([0, 140, 60]),   np.array([10, 255, 255]))
RED_RANGE_2 = (np.array([170, 140, 60]), np.array([180, 255, 255]))
WHITE_RANGE = (np.array([0, 0, 180]), np.array([180, 60, 255]))

MIN_WHITE_SPOT_AREA = 15
MAX_WHITE_SPOT_AREA_RATIO = 0.25  

def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def get_roi_mask(bgr_image: np.ndarray, shrink_ratio: float = 0.08) -> np.ndarray:
    """
    ROI sederhana: buang pinggiran gambar (bibir, dagu, area luar mulut) dengan
    mengambil kotak tengah citra. Ini asumsi foto sudah close-up ke rongga mulut,
    yang umum dipakai pada foto-foto pharyngitis screening.

    Kalau butuh ROI lebih presisi (segmentasi rongga mulut otomatis), ganti
    fungsi ini dengan pendekatan lain (mis. deteksi kontur elips gelap di tengah).
    """
    h, w = bgr_image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x0, x1 = int(w * shrink_ratio), int(w * (1 - shrink_ratio))
    y0, y1 = int(h * shrink_ratio), int(h * (1 - shrink_ratio))
    mask[y0:y1, x0:x1] = 255
    return mask

def detect_redness(bgr_image: np.ndarray, roi_mask: np.ndarray = None):
    """Kembalikan (persentase_area_merah, mask_merah_bersih)."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, *RED_RANGE_1)
    mask2 = cv2.inRange(hsv, *RED_RANGE_2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    if roi_mask is not None:
        red_mask = cv2.bitwise_and(red_mask, roi_mask)

    # Bersihkan noise kecil dan tutup lubang kecil
    kernel = np.ones((5, 5), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    roi_area = np.count_nonzero(roi_mask) if roi_mask is not None else red_mask.size
    red_area = np.count_nonzero(red_mask)
    redness_percent = (red_area / roi_area) * 100 if roi_area > 0 else 0.0

    return redness_percent, red_mask

def detect_white_spots(bgr_image: np.ndarray, roi_mask: np.ndarray = None):
    """
    Kembalikan (jumlah_bercak, persentase_luas_bercak, mask_putih_bersih, list_kontur).
    Pakai contour filtering supaya bercak kecil (eksudat/tonsilolit) yang relevan
    dipisahkan dari noise satu-dua piksel atau area terang besar (silau kamera).
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, *WHITE_RANGE)

    if roi_mask is not None:
        white_mask = cv2.bitwise_and(white_mask, roi_mask)

    kernel = np.ones((3, 3), np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    roi_area = np.count_nonzero(roi_mask) if roi_mask is not None else white_mask.size
    max_allowed_area = roi_area * MAX_WHITE_SPOT_AREA_RATIO

    valid_contours = []
    total_spot_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if MIN_WHITE_SPOT_AREA <= area <= max_allowed_area:
            valid_contours.append(c)
            total_spot_area += area

    spot_count = len(valid_contours)
    spot_area_percent = (total_spot_area / roi_area) * 100 if roi_area > 0 else 0.0

    clean_white_mask = np.zeros_like(white_mask)
    cv2.drawContours(clean_white_mask, valid_contours, -1, 255, thickness=cv2.FILLED)

    return spot_count, spot_area_percent, clean_white_mask, valid_contours

def smooth_mask_for_display(mask: np.ndarray, close_kernel_size: int = 21) -> np.ndarray:
    """Haluskan mask HANYA untuk tampilan overlay: gabungkan bercak-bercak yang
    berdekatan jadi satu area yang nyambung (closing kernel besar), lalu buang
    noise sisa kecil (opening kernel kecil). Mask hasil fungsi ini TIDAK dipakai
    untuk hitung redness_percent — biar angka yang sudah dikalibrasi tetap sama,
    ini murni kosmetik supaya overlay tidak bolong-bolong mengikuti tekstur."""
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
    smoothed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    smoothed = cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return smoothed

def make_overlay(bgr_image: np.ndarray, red_mask: np.ndarray, white_mask: np.ndarray,
                  white_contours=None, smooth_red: bool = True) -> np.ndarray:
    """Visualisasi: area merah dioverlay semi-transparan merah, bercak putih dilingkari kuning.
    smooth_red=True (default): area merah digabung dulu (lihat smooth_mask_for_display) supaya
    tampilannya solid/nyambung, bukan bercak-bercak kecil mengikuti tekstur pembuluh darah."""
    overlay = bgr_image.copy()

    display_red_mask = smooth_mask_for_display(red_mask) if smooth_red else red_mask

    red_layer = np.zeros_like(bgr_image)
    red_layer[:, :] = (0, 0, 255)  # BGR merah
    red_alpha_mask = (display_red_mask > 0)
    overlay[red_alpha_mask] = cv2.addWeighted(
        bgr_image, 0.5, red_layer, 0.5, 0
    )[red_alpha_mask]

    if white_contours:
        cv2.drawContours(overlay, white_contours, -1, (0, 255, 255), 2)  # kuning, BGR

    return overlay

def _heuristic_verdict(redness_percent: float, spot_count: int, spot_area_percent: float) -> str:
    """Aturan sederhana, HARUS dikalibrasi ulang pakai data nyata sebelum dipakai serius."""
    flags = []
    if redness_percent > 25:
        flags.append("kemerahan signifikan")
    elif redness_percent > 10:
        flags.append("kemerahan ringan-sedang")

    if spot_count >= 3 or spot_area_percent > 3:
        flags.append("bercak putih multipel (kemungkinan eksudat)")
    elif spot_count > 0:
        flags.append("bercak putih terlokalisir")

    if not flags:
        return "Tidak ada indikasi visual mencolok dari analisis warna."
    return "Indikasi: " + ", ".join(flags) + "."


def analyze_throat_cv(pil_image: Image.Image, use_center_roi: bool = True) -> dict:
    """Fungsi utama — panggil ini dari Streamlit."""
    bgr = _pil_to_bgr(pil_image)
    roi_mask = get_roi_mask(bgr) if use_center_roi else None

    redness_percent, red_mask = detect_redness(bgr, roi_mask)
    spot_count, spot_area_percent, white_mask, contours = detect_white_spots(bgr, roi_mask)
    overlay_bgr = make_overlay(bgr, red_mask, white_mask, contours)

    return {
        "redness_percent": round(redness_percent, 2),
        "white_spot_count": spot_count,
        "white_spot_area_pct": round(spot_area_percent, 2),
        "overlay_image": _bgr_to_pil(overlay_bgr),
        "verdict": _heuristic_verdict(redness_percent, spot_count, spot_area_percent),
        "red_mask_image": Image.fromarray(red_mask),
        "white_mask_image": Image.fromarray(white_mask),
        "roi_mask_image": Image.fromarray(roi_mask) if roi_mask is not None else None,
    }

"""
import streamlit as st
from throat_cv_detector import analyze_throat_cv

uploaded_file = st.file_uploader("Upload foto tenggorokan", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    result = analyze_throat_cv(image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Foto asli", use_container_width=True)
    with col2:
        st.image(result["overlay_image"], caption="Overlay deteksi (merah=eritema, kuning=bercak putih)",
                  use_container_width=True)

    st.metric("Persentase area kemerahan", f"{result['redness_percent']}%")
    st.metric("Jumlah bercak putih terdeteksi", result["white_spot_count"])
    st.metric("Persentase luas bercak putih", f"{result['white_spot_area_pct']}%")
    st.info(result["verdict"])
"""