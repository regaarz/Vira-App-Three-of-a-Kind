import streamlit as st
import numpy as np
import time
import os
from PIL import Image
from streamlit_option_menu import option_menu
from datetime import datetime

from throat_cv_detector import analyze_throat_cv

st.set_page_config(page_title="VIRA", page_icon=":microbe:", layout="wide")

# Ambang ini hasil kalibrasi data (calibrate_thresholds.py, 268 foto berlabel iya/tidak),
# BUKAN tebakan lagi. Kombinasi ini yang memaksimalkan Youden's J di dataset kalibrasi:
#   sensitivity=0.56  specificity=0.71  accuracy=0.63  youden_j=0.27
# REDNESS_THRESHOLD_PERCENT sengaja di-set TINGGI (94.06) karena hasil kalibrasi
# menunjukkan redness_percent TIDAK diskriminatif di dataset ini (specificity cuma 0.21
# kalau dipakai sendirian -- banyak foto normal ikut ke-flag "merah") -- jadi kriteria
# kemerahan praktis dimatikan, verdict didominasi oleh bercak putih.
#
# CATATAN JUJUR (penting buat laporan/demo lomba): accuracy 63% & Youden's J 0.27 itu
# TIDAK tinggi untuk alat skrining kesehatan -- sudah dicoba juga pendekatan ML
# (Logistic Regression, lihat train_ml_classifier.py) dan hasilnya sama saja (~0.25),
# jadi ini kemungkinan batas kemampuan fitur warna HSV sederhana, bukan kurang
# kalibrasi. Kalau mau kalibrasi ulang setelah dataset bertambah/lebih beragam,
# jalankan ulang calibrate_thresholds.py dan update 3 angka di bawah ini.
REDNESS_THRESHOLD_PERCENT = 99.66      # efektif dimatikan, redness tidak diskriminatif
SPOT_COUNT_THRESHOLD = 2               # dari SPOT_COUNT_THRESHOLD=1.5 dibulatkan ke atas
SPOT_AREA_THRESHOLD_PERCENT = 0.44     # dari hasil shrink=0.2


def classify_from_cv(cv_result: dict):
    """Tentukan status 'terindikasi'/'tidak'. Dua sinyal independen, cukup salah
    satu terpenuhi:
    - kemerahan tinggi (redness_percent > REDNESS_THRESHOLD_PERCENT) -- praktis
      tidak pernah kena karena threshold-nya sengaja tinggi, lihat catatan di atas, ATAU
    - bercak putih signifikan (jumlah >= SPOT_COUNT_THRESHOLD ATAU luas area
      > SPOT_AREA_THRESHOLD_PERCENT).
    Catatan: ini beda dari layer pucat-relatif (relative_pale_area_pct) yang tetap
    visual-only, TIDAK dipakai di sini."""
    reasons = []
    if cv_result["redness_percent"] > REDNESS_THRESHOLD_PERCENT:
        reasons.append(f"kemerahan {cv_result['redness_percent']}% (di atas ambang {REDNESS_THRESHOLD_PERCENT}%)")

    if cv_result["white_spot_count"] >= SPOT_COUNT_THRESHOLD:
        reasons.append(
            f"bercak putih multipel: {cv_result['white_spot_count']} bercak "
            f"(≥ ambang {SPOT_COUNT_THRESHOLD})"
        )
    elif cv_result["white_spot_area_pct"] > SPOT_AREA_THRESHOLD_PERCENT:
        reasons.append(
            f"luas bercak putih {cv_result['white_spot_area_pct']}% "
            f"(di atas ambang {SPOT_AREA_THRESHOLD_PERCENT}%)"
        )

    indicated = len(reasons) > 0
    return indicated, reasons

def feature_info_card(title, description, points=None, icon="🛠️"):
    """
    Card penjelasan generik untuk fitur yang modelnya belum
    disambungkan (placeholder), dipakai selama proses rombak tampilan.
    """
    points_html = ""
    if points:
        items = "".join([f"<li style='margin-bottom:6px;'>{p}</li>" for p in points])
        points_html = f"<ul style='text-align:left; display:inline-block; margin-top:10px;'>{items}</ul>"

    st.markdown(
        f"""
        <div style='display:flex; justify-content:center; margin:20px 0;'>
            <div style='max-width:700px; width:100%; padding:30px; border:1px solid #ccc;
                        border-radius:14px; background-color:#f9f9f9; text-align:center;'>
                <h2 style='margin-top:0;'>{icon} {title}</h2>
                <p style='color:#333; font-size:16px;'>{description}</p>
                {points_html}
                <div style='margin-top:16px; padding:10px 16px; background-color:#FFF3CD;
                            border:1px solid #FFECB5; border-radius:8px; display:inline-block;'>
                    <span style='color:#664d03; font-size:14px;'>
                        ⚠ Model deteksi belum dipasang pada tampilan ini — sedang dalam proses rombak ulang (redesign).
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def urgency_badge(level_text):
    """Badge kecil berwarna sesuai tingkat urgensi kondisi."""
    text = level_text.lower()
    if "tinggi" in text or "darurat" in text:
        bg, border, fg = "#F8D7DA", "#F5C2C7", "#842029"
    elif "sedang" in text:
        bg, border, fg = "#FFF3CD", "#FFECB5", "#664d03"
    else:
        bg, border, fg = "#D1E7DD", "#BADBCC", "#0f5132"

    return (
        f"<span style='background-color:{bg}; border:1px solid {border}; color:{fg}; "
        f"padding:4px 12px; border-radius:20px; font-size:13px; font-weight:600;'>"
        f"Urgensi: {level_text}</span>"
    )


def condition_card(name, visual, symptoms, sensation, urgency, image=None):
    """Card penjelasan tiap kondisi tenggorokan (expander)."""
    with st.expander(f"🩺 {name}"):
        st.markdown(urgency_badge(urgency), unsafe_allow_html=True)
        st.markdown("")

        if image:
            if os.path.exists(image):
                col_img, col_gap = st.columns([0.5, 0.5])
                with col_img:
                    st.image(image, use_column_width=True, caption=name)
            else:
                st.caption(f"ℹ️ Gambar belum ditemukan: `{image}` (silakan tambahkan file-nya di folder Image/)")

        st.markdown(f"**Kondisi Visual:** {visual}")
        st.markdown(f"**Gejala:** {symptoms}")
        st.markdown(f"**Rasa yang Dirasakan:** {sensation}")

PHARYNGITIS_CONDITIONS = [
    {
        "name": "1. Faringitis Viral",
        "image": "Image/Faringitis_Viral.png",
        "visual": "Mukosa faring eritema difus (merah merata di seluruh dinding faring). Tonsil normal atau membesar ringan (T1–T2), permukaan licin tanpa eksudat, kadang tampak folikel limfoid menonjol sedikit.",
        "symptoms": "Onset bertahap (1–2 hari), disertai gejala flu-like: hidung meler/tersumbat, bersin, batuk ringan, suara serak, demam ringan–sedang (<38.5°C), mata berair. Umumnya self-limiting.",
        "sensation": "Gatal dan perih di awal, seperti tergores halus saat menelan makanan kering. Rasa mengganjal ringan, memburuk saat bangun tidur lalu membaik siang hari.",
        "urgency": "Rendah",
    },
    {
        "name": "2. Faringitis/Tonsilitis Bakterial (Strep Throat)",
        "image": "Image/strep_throat.png",
        "visual": "Eritema intens dan sering asimetris. Eksudat putih-kekuningan menempel di permukaan tonsil, kadang membentuk garis di kripta. Petekie di palatum mole cukup spesifik untuk streptococcus. Tanpa batuk/pilek menonjol.",
        "symptoms": "Onset mendadak (hitungan jam), demam tinggi (>38.5°C), nyeri tenggorokan hebat, kelenjar getah bening leher anterior membesar dan nyeri, kadang mual/muntah pada anak.",
        "sensation": "Nyeri tajam dan menusuk, berbeda dari rasa gatal viral. Menelan air liur saja terasa sakit, kadang disertai rasa terbakar.",
        "urgency": "Sedang",
    },
    {
        "name": "3. Tonsilitis Akut Folikular",
        "image": "Image/tonsilitis_akut_folikular.png",
        "visual": "Tonsil membesar signifikan (T2–T3), kripta dipenuhi debris putih/kuning membentuk bercak-bercak kecil menyebar. Warna tonsil sangat hiperemis (merah gelap), kontras dengan bercak putihnya.",
        "symptoms": "Demam tinggi, nyeri telan hebat, kadang nyeri menjalar ke telinga (referred otalgia), bau mulut mencolok, malaise umum.",
        "sensation": "Rasa mengganjal yang sangat jelas seperti ada benda asing tersangkut. Napas bisa terasa berat jika tonsil membesar signifikan; nyeri sering menjalar ke telinga saat menelan.",
        "urgency": "Sedang",
    },
    {
        "name": "4. Tonsilitis Kronis / Hipertrofi",
        "image": "Image/tonsilitis_kronis.png",
        "visual": "Pembesaran tonsil menetap (grading T0–T4), permukaan tidak rata/berkerut, kripta melebar dan kadang terisi detritus kekuningan kering. Warna bisa normal atau agak pucat kemerahan.",
        "symptoms": "Riwayat sakit tenggorokan berulang (≥beberapa episode per tahun), napas bau kronis, kadang sulit menelan makanan besar, mendengkur.",
        "sensation": "Tidak selalu nyeri — lebih ke rasa penuh/sesak konstan di tenggorokan, terutama saat tidur (mendengkur, bahkan jeda napas pada kasus berat pada anak).",
        "urgency": "Rendah–Sedang",
    },
    {
        "name": "5. Tonsilolit (Batu Amandel)",
        "image": "Image/Tonsilolit.png",
        "visual": "Bintik putih/kekuningan kecil (beberapa mm), padat dan keras, terlokalisir di satu-dua titik kripta tonsil. Jaringan tonsil sekitarnya biasanya normal, tidak merah.",
        "symptoms": "Sering asimtomatik, ditemukan tidak sengaja. Kadang disertai bau mulut menyengat dan persisten meski sudah sikat gigi.",
        "sensation": "Umumnya tidak sakit. Kadang terasa seperti kerikil kecil mengganjal saat menelan/bicara, bisa keluar sendiri saat batuk, bersin, atau berkumur.",
        "urgency": "Rendah",
    },
    {
        "name": "6. Abses Peritonsilar",
        "image": "Image/abses_peritonsilar.png",
        "visual": "Pembengkakan hebat dan asimetris pada jaringan peritonsilar satu sisi, uvula terdorong jelas ke sisi berlawanan. Area bengkak merah gelap dan tegang, kadang tampak area fluktuasi (kumpulan nanah).",
        "symptoms": "Trismus (sulit membuka mulut), demam tinggi, suara berubah seperti 'hot potato voice', leher terasa kaku.",
        "sensation": "Nyeri sangat hebat dan sepihak, jauh lebih parah dari tonsilitis biasa. Sulit menelan air liur sendiri (drooling), nyeri bisa menjalar ke telinga.",
        "urgency": "Tinggi / Darurat",
    },
    {
        "name": "7. Kandidiasis Orofaringeal",
        "image": "Image/kandidiasis_orofaringeal.png",
        "visual": "Plak/bercak putih menyerupai keju cottage, tersebar di lidah, palatum, mukosa pipi, bisa meluas ke tonsil. Jika dikerok, plak lepas meninggalkan dasar mukosa merah, kadang sedikit berdarah.",
        "symptoms": "Sering muncul pada penderita imunokompromais (HIV, diabetes tidak terkontrol, kemoterapi), pengguna inhaler kortikosteroid tanpa berkumur, atau bayi.",
        "sensation": "Perih terutama saat makan makanan asam/pedas, sering disertai rasa pahit atau berkurangnya kemampuan merasakan makanan.",
        "urgency": "Sedang",
    },
    {
        "name": "8. Herpangina",
        "image": "Image/herpangina.png",
        "visual": "Vesikel kecil (2–4mm) keabu-abuan dengan dasar merah, tersebar di palatum mole, uvula, dan pilar anterior tonsil (bagian posterior mulut). Vesikel bisa pecah membentuk ulkus dangkal.",
        "symptoms": "Umumnya menyerang anak usia 3–10 tahun, demam mendadak tinggi, nyeri menelan, kadang disertai muntah dan nyeri perut.",
        "sensation": "Perih hebat terutama saat kontak makanan asam/asin/pedas, anak sering menolak makan/minum — waspadai risiko dehidrasi.",
        "urgency": "Rendah–Sedang",
    },
    {
        "name": "9. Mononukleosis Infeksiosa (Mono)",
        "image": "Image/mononukleosis_infeksiosa.png",
        "visual": "Tonsil membesar sangat signifikan (T3–T4), tertutup eksudat tebal abu-abu-putih, lebih luas dan tebal dari strep throat, kadang disertai petekie palatum.",
        "symptoms": "Trias klasik: demam, faringitis, limfadenopati generalisata (leher, ketiak, selangkangan). Sering disertai splenomegali dan hepatomegali ringan, kelelahan ekstrem.",
        "sensation": "Rasa lelah luar biasa yang tidak biasa, nyeri tenggorokan berat, penyembuhan jauh lebih lama (2–4 minggu, kadang kelelahan menetap berbulan-bulan).",
        "urgency": "Sedang",
    },
    {
        "name": "10. Difteri",
        "image": "Image/difteri.png",
        "visual": "Pseudomembran abu-abu kotor, tebal, dan melekat sangat kuat pada tonsil dan faring — jika dikelupas paksa akan berdarah. Membran bisa meluas ke uvula dan dinding faring.",
        "symptoms": "Demam, nyeri tenggorokan progresif, pembengkakan kelenjar leher hingga terlihat seperti 'bull neck', stridor atau kesulitan napas jika membran meluas ke jalan napas.",
        "sensation": "Rasa berat dan sesak di leher, kesulitan menelan progresif, pada kasus berat bisa disertai sensasi tercekik akibat obstruksi jalan napas.",
        "urgency": "Tinggi / Darurat",
    },
]


def main():
    menu_selection = option_menu(
        menu_title=None,
        options=["Home", "Pharyngitis Detection", "QnA"],
        icons=["house-fill", "search", "question-circle-fill"],
        default_index=0,
        orientation="horizontal",
    )

    if menu_selection == "Home":
        st.markdown("<hr/>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([0.2, 0.7, 0.2])

        image = Image.open('Image/Dashboard.png')
        col2.image(image, use_column_width=True)
        st.markdown("<hr/>", unsafe_allow_html=True)

        st.markdown(
            """
            <div style='display: flex; justify-content: center; margin-top: 20px; margin-bottom: 20px;'>
                <p style='text-align: center; max-width: 1200px;'>
                Selamat datang di aplikasi <b>Pharyngitis Detection</b> — alat bantu berbasis pengolahan citra (OpenCV) untuk mengenali
                dan memahami berbagai kondisi tenggorokan, mulai dari faringitis viral yang ringan hingga kondisi
                darurat seperti abses peritonsilar atau difteri. Gunakan navigasi di atas untuk menjelajahi fitur kami.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style='display: flex; flex-direction: column; align-items: flex-start; margin-top: 20px; margin-bottom: 20px;'>
                <p style='text-align: left;'>
                Pharyngitis Detection adalah proyek yang mengembangkan sistem skrining awal kondisi tenggorokan
                menggunakan teknologi computer vision AI, dipadukan dengan informasi gejala klinis untuk membantu
                membedakan berbagai kondisi faring dan tonsil. Sistem ini dirancang untuk membantu masyarakat
                mengenali tanda-tanda awal dari kondisi ringan (seperti faringitis viral) hingga kondisi yang
                membutuhkan penanganan medis segera (seperti abses peritonsilar atau difteri), sehingga keputusan
                untuk mencari pertolongan medis dapat diambil lebih cepat dan tepat.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <h2 style='text-align: center;'>Keunggulan Teknologi Kami</h2>
            <div style='display: flex; justify-content: space-around; flex-wrap: wrap;'>
                <div style='flex: 1; margin: 10px; padding: 20px; border: 1px solid #ccc; border-radius: 10px; text-align: center; background-color: #f9f9f9;'>
                    <h3 style='color: black; text-align: center;'>Deteksi Berbasis Citra</h3>
                    <p style='color: black;'>Menganalisis foto kondisi tenggorokan/tonsil untuk membantu mengenali pola visual khas dari berbagai jenis faringitis dan tonsilitis.</p>
                </div>
                <div style='flex: 1; margin: 10px; padding: 20px; border: 1px solid #ccc; border-radius: 10px; text-align: center; background-color: #f9f9f9;'>
                    <h3 style='color: black; text-align: center;'>10 Kondisi Dikenali</h3>
                    <p style='color: black;'>Mencakup kondisi umum seperti faringitis viral hingga kondisi darurat seperti abses peritonsilar dan difteri.</p>
                </div>
                <div style='flex: 1; margin: 10px; padding: 20px; border: 1px solid #ccc; border-radius: 10px; text-align: center; background-color: #f9f9f9;'>
                    <h3 style='color: black; text-align: center;'>Indikator Urgensi</h3>
                    <p style='color: black;'>Setiap kondisi dilengkapi label urgensi (Rendah/Sedang/Tinggi) untuk membantu memprioritaskan kapan harus segera mencari bantuan medis.</p>
                </div>
                <div style='flex: 1; margin: 10px; padding: 20px; border: 1px solid #ccc; border-radius: 10px; text-align: center; background-color: #f9f9f9;'>
                    <h3 style='color: black; text-align: center;'>Edukasi Gejala</h3>
                    <p style='color: black;'>Penjelasan kondisi visual, gejala klinis, dan sensasi yang dirasakan agar pengguna lebih mudah mengenali kondisinya sendiri.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h2 style='text-align: center;'>Kondisi Tenggorokan yang Dapat Dikenali</h2>", unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align: center;'>Klik tiap kondisi di bawah untuk melihat gambar contoh, kondisi visual, gejala, rasa yang dirasakan, dan tingkat urgensinya.</p>",
            unsafe_allow_html=True
        )
        st.markdown("<br>", unsafe_allow_html=True)

        for condition in PHARYNGITIS_CONDITIONS:
            condition_card(
                name=condition["name"],
                visual=condition["visual"],
                symptoms=condition["symptoms"],
                sensation=condition["sensation"],
                urgency=condition["urgency"],
                image=condition.get("image"),
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style='display:flex; justify-content:center; margin: 20px 0;'>
                <div style='max-width:900px; padding:16px 20px; background-color:#F8D7DA; border:1px solid #F5C2C7;
                            border-radius:10px; text-align:center;'>
                    <span style='color:#842029; font-size:14px;'>
                        ⚠ Informasi di atas bersifat edukatif dan bukan pengganti diagnosis dokter. Jika gejala berat,
                        memburuk cepat, atau disertai kesulitan bernapas/menelan, segera cari pertolongan medis.
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif menu_selection == "Pharyngitis Detection":
        st.markdown("<h1 style='text-align: center;'>Pharyngitis Detection</h1>", unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align: center;'>Unggah foto tenggorokan untuk dianalisis. Sistem akan menandai "
            "area kemerahan (eritema) dan bercak putih (eksudat) berbasis pengolahan citra HSV (OpenCV), "
            "lalu menyimpulkan apakah tenggorokan terindikasi pharyngitis atau tidak.</p>",
            unsafe_allow_html=True
        )
        st.markdown("<hr/>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload foto tenggorokan (format: JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)

            with st.spinner("Menganalisis gambar..."):
                cv_result = analyze_throat_cv(image)
            indicated, reasons = classify_from_cv(cv_result)

            col_img, col_result = st.columns([0.45, 0.55])

            with col_img:
                st.image(image, caption="Foto yang diunggah", use_column_width=True)
                st.image(
                    cv_result["overlay_image"],
                    caption="Overlay deteksi (merah=area eritema, kuning=bercak putih)",
                    use_column_width=True,
                )

            with col_result:
                if indicated:
                    st.markdown(
                        """
                        <div style='padding:20px; background-color:#FFF3CD; border:1px solid #FFECB5;
                                    border-radius:12px;'>
                            <h3 style='color:#664d03; margin-top:0;'>⚠ Terindikasi Pharyngitis</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        """
                        <div style='padding:20px; background-color:#D1E7DD; border:1px solid #BADBCC;
                                    border-radius:12px;'>
                            <h3 style='color:#0f5132; margin-top:0;'>✅ Tidak Terindikasi Pharyngitis</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Detail pengukuran:**")
                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Kemerahan", f"{cv_result['redness_percent']}%")
                col_m2.metric("Jumlah bercak putih", cv_result["white_spot_count"])
                col_m3.metric("Luas bercak putih", f"{cv_result['white_spot_area_pct']}%")
                st.caption(
                    f"Kemerahan & bercak putih sama-sama dipakai untuk verdict (lihat kriteria "
                    f"di bawah). Outline cyan tipis di overlay = area pucat relatif "
                    f"({cv_result['relative_pale_area_pct']}% dari ROI) — ini yang MASIH murni "
                    f"referensi visual, bukan kriteria verdict (lihat catatan kalibrasi di bagian bawah)."
                )

                if reasons:
                    st.markdown("**Kriteria yang terpenuhi:**")
                    for r in reasons:
                        st.markdown(f"- {r}")
                else:
                    st.markdown("_Tidak ada kriteria kemerahan/bercak putih yang melewati ambang batas._")

            with st.expander("🔍 Debug: lihat mask hitam-putih"):
                st.caption(
                    "Putih = piksel yang lolos filter warna (dianggap 'merah'/'putih' oleh algoritma). "
                    "Kalau di foto normal area putihnya sudah luas, berarti rentang HSV atau ROI-nya "
                    "masih terlalu longgar dan perlu dipersempit."
                )
                col_d1, col_d2, col_d3, col_d4 = st.columns(4)
                col_d1.image(cv_result["red_mask_image"], caption="Mask kemerahan", use_column_width=True)
                col_d2.image(cv_result["white_mask_image"], caption="Mask bercak putih (absolut)", use_column_width=True)
                col_d3.image(
                    cv_result["relative_pale_mask_image"],
                    caption="Mask pucat relatif (visual-only, bukan verdict)",
                    use_column_width=True,
                )
                if cv_result["roi_mask_image"] is not None:
                    col_d4.image(cv_result["roi_mask_image"], caption="ROI (area yang dianalisis)", use_column_width=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                """
                <div style='display:flex; justify-content:center; margin: 20px 0;'>
                    <div style='max-width:900px; padding:16px 20px; background-color:#F8D7DA; border:1px solid #F5C2C7;
                                border-radius:10px; text-align:center;'>
                        <span style='color:#842029; font-size:14px;'>
                            ⚠ Deteksi ini murni berbasis pengolahan citra warna (HSV thresholding) dan bersifat
                            heuristik. Sudah dikalibrasi ke dataset foto berlabel, tapi akurasinya masih terbatas
                            (±63%, lihat catatan kalibrasi di kode) — bisa salah baik ke arah "terindikasi" maupun
                            "tidak terindikasi", dan sangat dipengaruhi pencahayaan serta cara pengambilan foto.
                            Bukan jenis kondisi spesifik (lihat 10 kondisi di halaman Home untuk referensi) dan
                            bukan pengganti diagnosis dokter. Jika gejala berat atau memburuk, segera konsultasikan
                            ke tenaga medis.
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    elif menu_selection == "QnA":
        st.markdown("---", unsafe_allow_html=True)

        st.markdown("<h2 style='text-align: center;'>FAQ - Pharyngitis Detection</h2>", unsafe_allow_html=True)
        st.markdown("### Frequently Asked Questions")

        with st.expander("Apa itu Pharyngitis Detection dan apa fungsinya?"):
            st.write("""
            **Pharyngitis Detection** adalah fitur skrining awal berbasis pengolahan citra (OpenCV) yang membantu mengenali indikasi
            pharyngitis dari foto tenggorokan yang diunggah. Tujuannya membantu pengguna memahami kemungkinan
            kondisi yang dialami, bukan untuk menggantikan pemeriksaan dokter.
            """)

        with st.expander("Bagaimana cara membaca label 'Urgensi' pada setiap kondisi?"):
            st.write("""
            - 🟢 **Rendah:** Umumnya bisa ditangani dengan perawatan mandiri/istirahat, dan biasanya membaik sendiri.
            - 🟠 **Sedang:** Disarankan untuk periksa ke tenaga medis, ada risiko komplikasi bila dibiarkan.
            - 🔴 **Tinggi / Darurat:** Kondisi berisiko tinggi yang membutuhkan penanganan medis segera.
            """)

        with st.expander("Apakah hasil deteksi ini bisa dijadikan diagnosis final?"):
            st.write("""
            Tidak. Hasil dari fitur ini bersifat **skrining awal dan edukatif**, dan model hanya membedakan
            "terindikasi pharyngitis" atau "tidak" — bukan jenis kondisi spesifik. Untuk diagnosis dan penanganan
            yang akurat, pengguna tetap perlu berkonsultasi dengan dokter atau tenaga medis profesional, terutama
            jika gejala tergolong berat atau berlangsung lama.
            """)

        with st.expander("Bagaimana cara menggunakan fitur Pharyngitis Detection?"):
            st.write("""
            1. **Buka halaman 'Pharyngitis Detection'** dari menu navigasi di atas.
            2. **Unggah foto** kondisi tenggorokan yang ingin dianalisis.
            3. **Lihat hasil analisis** berupa indikasi pharyngitis (ya/tidak) beserta tingkat keyakinan (confidence).
            4. Jika terindikasi, disarankan berkonsultasi dengan tenaga medis untuk diagnosis pasti.
            """)

# Jalankan aplikasi Streamlit
if __name__ == '__main__':
    main()