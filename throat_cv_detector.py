import cv2
import numpy as np
from PIL import Image

RED_RANGE_1 = (np.array([0, 140, 60]),   np.array([10, 255, 255]))
RED_RANGE_2 = (np.array([170, 140, 60]), np.array([180, 255, 255]))
WHITE_RANGE = (np.array([0, 0, 180]), np.array([180, 60, 255]))

MIN_WHITE_SPOT_AREA = 15
MAX_WHITE_SPOT_AREA_RATIO = 0.25  

def _odd(n) -> int:
    """Bulatkan ke integer ganjil terdekat ke atas (kernel OpenCV harus ganjil)."""
    n = int(round(n))
    if n < 1:
        n = 1
    return n if n % 2 == 1 else n + 1


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def normalize_illumination(bgr_image: np.ndarray, clahe_clip_limit: float = 2.0,
                            clahe_grid_size: int = 8) -> np.ndarray:
    """
    Preprocessing untuk normalisasi kontras/exposure SEBELUM konversi ke HSV.

    CATATAN HASIL EKSPERIMEN: versi awal fungsi ini juga menerapkan gray-world
    white balance (skala ulang channel R/G/B supaya rata-ratanya abu-abu netral).
    Setelah dikalibrasi ulang di 268 foto, itu justru MENURUNKAN Youden's J
    (0.27 -> 0.25) dan menghancurkan redness_percent sebagai fitur diskriminatif
    (cutoff optimalnya jatuh ke ~0.19%, dari sensitivity/specificity yang jauh
    lebih lemah). Penyebabnya: gray-world WB mengasumsikan rata-rata warna foto
    "seharusnya" netral, jadi otomatis meredam channel merah pada foto yang
    memang didominasi merah (jaringan meradang) — persis sinyal yang mau kita
    pertahankan. Bagian gray-world WB sudah DIHAPUS karena itu.

    Yang tersisa: CLAHE (adaptive histogram equalization) pada channel V (HSV)
    SAJA. Ini tidak menyentuh Hue/Saturation sama sekali (basis RED_RANGE /
    WHITE_RANGE kita).

    HASIL KALIBRASI ULANG (268 foto, single-feature Youden's J):
      - white_spot_count:    0.20 -> 0.31  (membaik, dipakai)
      - white_spot_area_pct: 0.17 -> 0.31  (membaik, dipakai)
      - redness_percent:     0.18 -> 0.08  (memburuk parah, specificity jatuh
                              ke 0.21 — JANGAN dipakai untuk redness)

    Kesimpulan: CLAHE-di-V membantu deteksi bercak putih yang tadinya
    under-exposed (pucat tapi gelap, gagal lolos WHITE_RANGE V>=180), tapi
    meratakan variasi Value antar foto yang jadi sinyal diskriminatif redness.
    Karena itu di analyze_throat_cv(), fungsi ini HANYA dipakai untuk basis
    detect_white_spots() / detect_relative_pale_regions() — detect_redness()
    tetap jalan di atas bgr_image ASLI, tanpa fungsi ini.

    Return: citra BGR ternormalisasi, ukuran & tipe sama seperti input.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(clahe_grid_size, clahe_grid_size))
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    normalized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return normalized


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


def detect_redness_intensity(bgr_image: np.ndarray, roi_mask: np.ndarray = None,
                              broad_hue_halfwidth: float = 15.0,
                              weighted_hue_falloff: float = 25.0):
    """
    HIPOTESIS YANG DIUJI: redness_percent (luas area yang lolos cutoff biner
    RED_RANGE) lemah membedakan sakit vs normal (youden_j~0.08-0.09) kemungkinan
    karena jaringan mulut/tenggorokan MEMANG merah muda secara alami -- begitu
    "cukup merah" untuk lolos cutoff, area merah muda normal dan merah pekat
    radang dihitung SAMA. Dua metrik di bawah ini kontinu (bukan biner luas
    area), mengukur INTENSITAS/KEPEKATAN merah, bukan luasnya:

    - redness_mean_saturation: rata-rata Saturation piksel yang hue-nya di
      rentang merah (broad band, tanpa filter S/V ketat seperti RED_RANGE).
      Radang -> cenderung merah pekat (S tinggi). Normal -> merah muda (S lebih
      rendah). Kalau tidak ada piksel di rentang hue merah sama sekali, return 0.
    - redness_weighted_score: tiap piksel di ROI diberi bobot = kedekatan hue-nya
      ke merah (segitiga, 0 di luar +-weighted_hue_falloff derajat) dikali
      saturasi ternormalisasi (S/255), lalu dirata-rata ke SELURUH ROI (bukan
      cuma piksel yang lolos filter hue). Ini gabungan luas+intensitas tanpa
      threshold biner sama sekali, dan tidak pernah kosong/undefined seperti
      metrik pertama.

    BELUM TERVALIDASI -- ini metrik baru untuk diuji lewat calibrate.py,
    dibandingkan ke redness_percent yang sudah ada. Kalau salah satu terbukti
    jauh lebih diskriminatif, baru pertimbangkan menggantikan redness_percent
    di classify_from_cv / kombinasi threshold.

    Return: (redness_mean_saturation, redness_weighted_score) -- keduanya float.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_channel, s_channel = hsv[:, :, 0], hsv[:, :, 1]

    roi_bool = (roi_mask > 0) if roi_mask is not None else np.ones(h_channel.shape, dtype=bool)

    # Jarak hue ke merah (hue OpenCV 0-180 derajat, merah ada di 0 DAN 180 -> wrap)
    hue_dist = np.minimum(h_channel, 180.0 - h_channel)

    # --- Metrik 1: rata-rata saturation di piksel ber-hue merah (broad band) ---
    broad_hue_mask = (hue_dist <= broad_hue_halfwidth) & roi_bool
    if np.any(broad_hue_mask):
        redness_mean_saturation = float(s_channel[broad_hue_mask].mean())
    else:
        redness_mean_saturation = 0.0

    # --- Metrik 2: skor kontinu gabungan luas+intensitas, seluruh ROI ---
    hue_weight = np.clip(1.0 - (hue_dist / weighted_hue_falloff), 0.0, 1.0)
    pixel_score = hue_weight * (s_channel / 255.0)
    roi_pixel_count = np.count_nonzero(roi_bool)
    if roi_pixel_count > 0:
        redness_weighted_score = float(pixel_score[roi_bool].mean())
    else:
        redness_weighted_score = 0.0

    return redness_mean_saturation, redness_weighted_score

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

def detect_relative_pale_regions(bgr_image: np.ndarray, roi_mask: np.ndarray = None,
                                  percentile: float = 83.0,
                                  min_blob_area_ratio: float = 0.0008):
    """
    Deteksi area 'pucat/putih' secara RELATIF terhadap jaringan sekitarnya di foto
    itu sendiri — bukan threshold warna absolut seperti detect_white_spots().

    PENTING (hasil eksperimen): pendekatan ini basisnya adalah ranking piksel
    ter-pucat DALAM satu foto, jadi secara matematis dia akan SELALU menandai
    kira-kira (100 - percentile)% piksel paling pucat di ROI, baik foto itu
    "sakit" maupun "normal". Artinya persentase yang dikembalikan TIDAK bisa
    dipakai sebagai angka pembeda otomatis (tidak seperti redness_percent yang
    terbukti diskriminatif). Fungsi ini HANYA untuk layer visual tambahan yang
    membantu mata manusia melihat area kontras-pucat yang mencolok di foto —
    JANGAN dipakai sebagai kriteria di _heuristic_verdict / classify_from_cv.

    Cara kerja:
    1. Pre-smoothing (median blur) untuk membuang tekstur pembuluh darah halus,
       supaya baseline lokal tidak ikut "melihat" urat-urat kecil sebagai kontras.
    2. Baseline lokal = Gaussian blur besar dari citra yang sudah di-pre-smooth.
       Kernel blur & pre-smoothing dibuat PROPORSIONAL ke diagonal gambar (bukan
       angka piksel tetap), supaya konsisten di foto 480px maupun 842px.
    3. Piksel ditandai "pucat" kalau value-nya lebih terang DAN/ATAU saturation-nya
       lebih rendah dibanding baseline lokal di titik itu (delta terhadap sekitarnya,
       bukan terhadap angka absolut -> otomatis menyesuaikan pencahayaan tiap foto).
    4. Threshold pakai percentile dalam ROI (default 83 -> ambil ~17% piksel
       paling pucat), bukan cutoff HSV tetap.
    5. Morphological cleaning + filter luas blob minimum, supaya hasilnya berupa
       area pucat yang cukup besar/kasar, bukan noise piksel-piksel lepas yang
       masih mengikuti tekstur pembuluh darah.

    Return: (mask_pucat_bersih, persentase_luas_pucat_relatif)
    """
    h, w = bgr_image.shape[:2]
    diag = float(np.sqrt(h * h + w * w))

    # 1. Pre-smoothing proporsional ke ukuran gambar, buang tekstur halus
    pre_smooth_k = min(_odd(diag * 0.012), 25)  # dibatasi 25 supaya tetap cepat
    pre_smoothed = cv2.medianBlur(bgr_image, pre_smooth_k)

    hsv = cv2.cvtColor(pre_smoothed, cv2.COLOR_BGR2HSV).astype(np.float32)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # 2. Baseline lokal: Gaussian blur besar, kernel proporsional ke diagonal gambar
    blur_k = _odd(diag * 0.07)
    baseline_s = cv2.GaussianBlur(s_channel, (blur_k, blur_k), 0)
    baseline_v = cv2.GaussianBlur(v_channel, (blur_k, blur_k), 0)

    # 3. Delta relatif terhadap baseline lokal (bukan angka absolut)
    delta_v = v_channel - baseline_v   # positif = lebih terang dari sekitarnya
    delta_s = baseline_s - s_channel   # positif = lebih rendah saturasi dari sekitarnya
    pale_score = delta_v + delta_s     # skor gabungan, bobot value:saturasi = 1:1

    roi_bool = (roi_mask > 0) if roi_mask is not None else np.ones((h, w), dtype=bool)
    scores_in_roi = pale_score[roi_bool]
    if scores_in_roi.size == 0:
        return np.zeros((h, w), dtype=np.uint8), 0.0

    # 4. Cutoff berbasis percentile relatif terhadap foto itu sendiri
    cutoff = np.percentile(scores_in_roi, percentile)
    pale_mask = np.zeros((h, w), dtype=np.uint8)
    pale_mask[(pale_score >= cutoff) & roi_bool] = 255

    # 5a. Bersihkan noise piksel lepas + gabungkan area berdekatan
    pale_mask = cv2.morphologyEx(pale_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    close_k = _odd(diag * 0.012)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    pale_mask = cv2.morphologyEx(pale_mask, cv2.MORPH_CLOSE, close_kernel)

    # 5b. Buang blob yang masih terlalu kecil (sisa tekstur, bukan area pucat nyata)
    roi_area = np.count_nonzero(roi_bool)
    min_blob_area = max(20, roi_area * min_blob_area_ratio)

    contours, _ = cv2.findContours(pale_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(pale_mask)
    kept_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_blob_area:
            cv2.drawContours(clean_mask, [c], -1, 255, thickness=cv2.FILLED)
            kept_area += area

    pale_area_percent = (kept_area / roi_area) * 100 if roi_area > 0 else 0.0
    return clean_mask, pale_area_percent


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
                  white_contours=None, smooth_red: bool = True,
                  relative_pale_mask: np.ndarray = None) -> np.ndarray:
    """Visualisasi: area merah dioverlay semi-transparan merah, bercak putih dilingkari kuning.
    smooth_red=True (default): area merah digabung dulu (lihat smooth_mask_for_display) supaya
    tampilannya solid/nyambung, bukan bercak-bercak kecil mengikuti tekstur pembuluh darah.

    relative_pale_mask (opsional): hasil detect_relative_pale_regions(), digambar sebagai
    OUTLINE CYAN TIPIS SAJA — sengaja dibuat visual berbeda dari merah (eritema, verdict)
    dan kuning (bercak putih absolut, verdict). Ini murni referensi tambahan untuk mata
    manusia ("area kontras-pucat di foto ini"), TIDAK merepresentasikan bagian dari verdict."""
    overlay = bgr_image.copy()

    display_red_mask = smooth_mask_for_display(red_mask) if smooth_red else red_mask

    red_layer = np.zeros_like(bgr_image)
    red_layer[:, :] = (0, 0, 255)  # BGR merah
    red_alpha_mask = (display_red_mask > 0)
    overlay[red_alpha_mask] = cv2.addWeighted(
        bgr_image, 0.5, red_layer, 0.5, 0
    )[red_alpha_mask]

    if relative_pale_mask is not None:
        pale_contours, _ = cv2.findContours(relative_pale_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, pale_contours, -1, (255, 255, 0), 1)  # cyan tipis, BGR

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


def analyze_throat_cv(pil_image: Image.Image, use_center_roi: bool = True,
                       roi_shrink_ratio: float = 0.2) -> dict:
    """Fungsi utama — panggil ini dari Streamlit.

    roi_shrink_ratio: seberapa besar pinggiran gambar dibuang sebelum analisis
    warna (lihat get_roi_mask()). HASIL KALIBRASI di 268 foto (lihat
    calibrate.py --roi-shrink): kombinasi Youden's J terbaik ada di plateau
    shrink_ratio 0.2-0.25 (youden_j=0.36, naik dari 0.31 di shrink 0.08 lama),
    lalu turun tajam di 0.3 (youden_j=0.28). Default diubah dari 0.08 -> 0.2
    berdasarkan ini. Tetap dibuat jadi parameter (bukan konstanta tetap) supaya
    bisa diuji ulang lewat calibrate.py --roi-shrink kalau dataset berubah.
    """
    bgr = _pil_to_bgr(pil_image)
    roi_mask = get_roi_mask(bgr, shrink_ratio=roi_shrink_ratio) if use_center_roi else None

    # Preprocessing dipisah PER FITUR berdasarkan hasil kalibrasi ulang:
    # - CLAHE-di-V (normalize_illumination) TERBUKTI menaikkan youden_j white_spot_count
    #   (0.20 -> 0.31) dan white_spot_area_pct (0.17 -> 0.31), jadi dipakai untuk white spot.
    # - Tapi CLAHE-di-V juga TERBUKTI merusak redness_percent (youden_j turun ke 0.08,
    #   specificity cuma 0.21) — kemungkinan karena redness bergantung ke Value absolut,
    #   dan CLAHE meratakan variasi Value antar foto yang justru jadi sinyal diskriminatif.
    #   Jadi redness tetap pakai `bgr` ASLI, tanpa preprocessing.
    # Overlay ke user tetap dibuat dari `bgr` asli (lihat make_overlay di bawah),
    # supaya tampilan foto untuk user tidak berubah warnanya.
    detection_bgr = normalize_illumination(bgr)

    redness_percent, red_mask = detect_redness(bgr, roi_mask)
    redness_mean_saturation, redness_weighted_score = detect_redness_intensity(bgr, roi_mask)
    spot_count, spot_area_percent, white_mask, contours = detect_white_spots(detection_bgr, roi_mask)

    # Layer visual tambahan (percentile-based, relatif per-foto). TIDAK dipakai di
    # _heuristic_verdict / classify_from_cv — lihat catatan di detect_relative_pale_regions().
    relative_pale_mask, relative_pale_area_pct = detect_relative_pale_regions(detection_bgr, roi_mask)

    overlay_bgr = make_overlay(bgr, red_mask, white_mask, contours,
                                relative_pale_mask=relative_pale_mask)

    return {
        "redness_percent": round(redness_percent, 2),
        # Metrik eksperimental (belum dipakai di verdict/classify) -- lihat
        # detect_redness_intensity() untuk alasannya. Dikalibrasi lewat calibrate.py
        # untuk dibandingkan ke redness_percent.
        "redness_mean_saturation": round(redness_mean_saturation, 2),
        "redness_weighted_score": round(redness_weighted_score, 4),
        "white_spot_count": spot_count,
        "white_spot_area_pct": round(spot_area_percent, 2),
        # Info tambahan, murni untuk referensi visual manusia — bukan kriteria verdict.
        "relative_pale_area_pct": round(relative_pale_area_pct, 2),
        "overlay_image": _bgr_to_pil(overlay_bgr),
        "verdict": _heuristic_verdict(redness_percent, spot_count, spot_area_percent),
        "red_mask_image": Image.fromarray(red_mask),
        "white_mask_image": Image.fromarray(white_mask),
        "relative_pale_mask_image": Image.fromarray(relative_pale_mask),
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