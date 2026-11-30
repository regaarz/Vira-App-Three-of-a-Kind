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


def _gray_world_white_balance(bgr_image: np.ndarray) -> np.ndarray:
    """Koreksi color cast sederhana: asumsikan rata-rata warna di foto seharusnya
    abu-abu netral (gray-world assumption), lalu skalakan tiap channel B/G/R supaya
    rata-ratanya seimbang. Menyasar kasus foto dengan nuansa kebiruan/kekuningan
    dari white balance kamera yang beda-beda, yang bikin warna 'merah radang' atau
    'putih pucat' asli jadi meleset dari rentang HSV yang sudah dikalibrasi."""
    result = bgr_image.astype(np.float32)
    avg_b = float(np.mean(result[:, :, 0]))
    avg_g = float(np.mean(result[:, :, 1]))
    avg_r = float(np.mean(result[:, :, 2]))
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    scale_b = avg_gray / avg_b if avg_b > 1e-6 else 1.0
    scale_g = avg_gray / avg_g if avg_g > 1e-6 else 1.0
    scale_r = avg_gray / avg_r if avg_r > 1e-6 else 1.0

    result[:, :, 0] *= scale_b
    result[:, :, 1] *= scale_g
    result[:, :, 2] *= scale_r
    return np.clip(result, 0, 255).astype(np.uint8)


def _apply_clahe_brightness(bgr_image: np.ndarray, clip_limit: float = 2.0,
                            tile_grid_size=(8, 8)) -> np.ndarray:
    """Normalisasi foto under/over-exposed lewat CLAHE (adaptive histogram
    equalization) di channel L (lightness) pada ruang warna LAB -- cuma
    menyeimbangkan terang-gelap, tidak mengubah hue/saturasi, jadi aman dipakai
    sebelum HSV thresholding."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_equalized = clahe.apply(l_channel)
    lab_equalized = cv2.merge((l_equalized, a_channel, b_channel))
    return cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2BGR)


def preprocess_for_detection(bgr_image: np.ndarray) -> np.ndarray:
    """Normalisasi warna & pencahayaan SEBELUM HSV thresholding: gray-world white
    balance dulu (koreksi color cast), baru CLAHE (koreksi exposure). Cuma dipakai
    untuk menghitung fitur (redness/white spot/pale) -- overlay tetap digambar di
    foto ASLI (lihat make_overlay) supaya tampilannya tidak berubah aneh buat user,
    posisinya tetap align karena preprocessing tidak menggeser piksel, cuma ubah
    warnanya."""
    white_balanced = _gray_world_white_balance(bgr_image)
    normalized = _apply_clahe_brightness(white_balanced)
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
                              hue_reddish_max: float = 15.0):
    """
    Dua metrik KONTINU sebagai pelengkap redness_percent (yang mengukur luas area
    yang lolos cutoff biner RED_RANGE_1/2). redness_percent terbukti lemah secara
    diskriminatif (Youden's J ~0,09 pada kalibrasi 268 foto) -- salah satu dugaan
    penyebabnya: jaringan mulut/tenggorokan memang berwarna merah muda secara
    alami, sehingga banyak foto NORMAL pun punya area luas yang lolos cutoff
    biner. Masalahnya kemungkinan bukan di LUAS area, tapi di INTENSITAS/kepekatan
    warna merahnya -- dua metrik di bawah ini mencoba menangkap itu:

    1. redness_mean_saturation: di antara piksel yang hue-nya condong merah
       (H <= hue_reddish_max atau H >= 180-hue_reddish_max, TANPA syarat S/V
       minimum seperti RED_RANGE), berapa rata-rata saturasinya (dinormalisasi
       ke skala 0-100). Jaringan sehat (merah muda pudar) diharapkan
       menghasilkan rata-rata RENDAH; eritema (merah pekat) diharapkan
       menghasilkan rata-rata TINGGI, meski luas area yang lolos hue mirip.
    2. redness_weighted_score: rata-rata "bobot kemerahan" seluruh piksel di ROI
       (bukan cuma yang lolos threshold hue), dihitung dari perkalian kedekatan
       hue ke merah murni, saturasi, dan value -- soft-weighting kontinu, bukan
       potongan biner, supaya sensitif terhadap gradasi warna antarpiksel.

    PENTING: kedua metrik ini EKSPERIMENTAL dan belum pernah dikalibrasi ke data
    nyata sebelumnya -- apakah benar lebih diskriminatif dibanding redness_percent
    HARUS diuji lewat callibrate.py (lihat hasil single-feature Youden's J-nya)
    sebelum dipertimbangkan masuk ke classify_from_cv / verdict akhir.

    Return: (redness_mean_saturation, redness_weighted_score), keduanya skala 0-100.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_channel, s_channel, v_channel = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    roi_bool = (roi_mask > 0) if roi_mask is not None else np.ones(h_channel.shape, dtype=bool)

    # --- metrik 1: rata-rata saturasi di antara piksel ber-hue kemerahan ---
    reddish_hue = (h_channel <= hue_reddish_max) | (h_channel >= (180.0 - hue_reddish_max))
    reddish_in_roi = reddish_hue & roi_bool
    if np.count_nonzero(reddish_in_roi) > 0:
        redness_mean_saturation = float(np.mean(s_channel[reddish_in_roi])) / 255.0 * 100.0
    else:
        redness_mean_saturation = 0.0

    # --- metrik 2: skor kemerahan soft-weighted di seluruh ROI ---
    hue_dist_to_red = np.minimum(h_channel, 180.0 - h_channel)  # 0 (merah murni) .. 90 (hue berlawanan)
    hue_closeness = np.clip(1.0 - (hue_dist_to_red / 90.0), 0.0, 1.0)  # 1 (merah murni) .. 0 (berlawanan)
    weight = hue_closeness * (s_channel / 255.0) * (v_channel / 255.0)

    if np.count_nonzero(roi_bool) > 0:
        redness_weighted_score = float(np.mean(weight[roi_bool])) * 100.0
    else:
        redness_weighted_score = 0.0

    return round(redness_mean_saturation, 2), round(redness_weighted_score, 2)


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
                       apply_preprocessing: bool = True,
                       roi_shrink_ratio: float = 0.08) -> dict:
    """Fungsi utama — panggil ini dari Streamlit.

    apply_preprocessing=True (default): gray-world white balance + CLAHE dulu
    sebelum HSV thresholding (lihat preprocess_for_detection) -- ditujukan untuk
    kasus foto dengan color cast/exposure beda-beda yang bikin redness_percent
    atau white_spot_count meleset dari kalibrasi (0% padahal jaringan tampak
    merah/pucat jelas di mata manusia). Set False untuk reproduksi perilaku lama
    (berguna kalau mau bandingkan Youden's J sebelum vs sesudah preprocessing ini
    lewat callibrate.py --no-preprocessing).

    roi_shrink_ratio (default 0,08, sama seperti default get_roi_mask): rasio
    pemangkasan pinggiran citra untuk ROI. Diekspos di sini supaya callibrate.py
    bisa menguji nilai lain (mis. --roi-shrink 0.2) tanpa mengubah kode ini --
    TAPI nilai selain 0,08 BELUM PERNAH divalidasi di kalibrasi manapun yang
    sudah dilakukan; jangan cantumkan angka Youden's J untuk ROI selain 0,08 di
    laporan kecuali benar-benar sudah dijalankan dan dilihat hasilnya sendiri."""
    bgr = _pil_to_bgr(pil_image)
    detection_bgr = preprocess_for_detection(bgr) if apply_preprocessing else bgr
    roi_mask = get_roi_mask(detection_bgr, shrink_ratio=roi_shrink_ratio) if use_center_roi else None

    redness_percent, red_mask = detect_redness(detection_bgr, roi_mask)
    redness_mean_saturation, redness_weighted_score = detect_redness_intensity(detection_bgr, roi_mask)
    spot_count, spot_area_percent, white_mask, contours = detect_white_spots(detection_bgr, roi_mask)

    # Layer visual tambahan (percentile-based, relatif per-foto). TIDAK dipakai di
    # _heuristic_verdict / classify_from_cv — lihat catatan di detect_relative_pale_regions().
    relative_pale_mask, relative_pale_area_pct = detect_relative_pale_regions(detection_bgr, roi_mask)

    overlay_bgr = make_overlay(bgr, red_mask, white_mask, contours,
                                relative_pale_mask=relative_pale_mask)

    return {
        "redness_percent": round(redness_percent, 2),
        "redness_mean_saturation": redness_mean_saturation,
        "redness_weighted_score": redness_weighted_score,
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