"""
VIRA — Vision-based Identification and Risk Assessment
Skrining faringitis dari citra orofaring (EfficientNet-B0).

Struktur folder yang diharapkan:
    app.py
    requirements.txt
    .streamlit/config.toml
    Model/pharyngitis_effnet_final.pth
    Image/Dashboard.png            (opsional)
    Image/<gambar kondisi>.png     (opsional, untuk halaman Kondisi)

Jalankan:  streamlit run app.py
"""
import os
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_option_menu import option_menu

# ============================================================
# KONFIGURASI (sesuai Lampiran 5, Tabel L5.2 pada paper)
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_GLOB = "pharyngitis_effnet_final*.pth"
MODEL_DIRS = [BASE_DIR / "New", BASE_DIR / "ModelBaru", BASE_DIR / "model", BASE_DIR / "Model", BASE_DIR]
SUMMARY_FILENAME = "training_summary.json"

INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Urutan kelas keluaran model. Dicari otomatis dari training_summary.json (jika ada
# daftar kelas di dalamnya). Jika tidak ketemu, dipakai nilai cadangan di bawah.
# Folder dataset "iya" & "tidak" (urutan alfabet ImageFolder): iya=0, tidak=1  => positif = 0.
# >>> Jika hasil di aplikasi terbalik, ubah nilai cadangan ini (0 <-> 1). <<<
FALLBACK_POSITIVE_INDEX = 0
POSITIVE_WORDS = ("iya", "yes", "pharyngitis", "faringitis", "positif", "positive")
NEGATIVE_WORDS = ("tidak", "non", "no", "normal", "negatif", "negative")
CONFIDENCE_THRESHOLD = 0.65  # di bawah ini => "tidak yakin" (Subbab 3.7)
MAX_UPLOAD_MB = 10

# Latar belakang halaman. Ganti BACKGROUND dengan salah satu: "mint", "biru", "krem", "putih"
BACKGROUND = "mint"
BACKGROUNDS = {
    "mint": "radial-gradient(900px 520px at 6% -4%, rgba(20,145,127,.18), transparent 60%), "
            "radial-gradient(800px 520px at 100% 0%, rgba(15,118,110,.11), transparent 55%), "
            "linear-gradient(180deg,#EAF6F3 0%,#F8FCFB 100%) fixed",
    "biru":  "radial-gradient(900px 520px at 6% -4%, rgba(55,138,221,.18), transparent 60%), "
             "radial-gradient(800px 520px at 100% 0%, rgba(83,74,183,.09), transparent 55%), "
             "linear-gradient(180deg,#E8F1FB 0%,#F8FBFE 100%) fixed",
    "krem":  "radial-gradient(900px 520px at 6% -4%, rgba(239,159,39,.14), transparent 60%), "
             "linear-gradient(180deg,#FBF5EA 0%,#FFFFFF 100%) fixed",
    "putih": "#FFFFFF",
}

st.set_page_config(
    page_title="VIRA — Skrining Faringitis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# GAYA (CSS)
# ============================================================
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  --ink:#10302E; --ink-soft:#4A6664; --teal:#0F766E; --teal-dark:#0B4F4A;
  --teal-soft:#E3F3F0; --coral:#D9482B; --coral-soft:#FCE9E4;
  --amber:#B7791F; --amber-soft:#FFF4D6; --green:#2F855A; --green-soft:#E3F5EA;
  --line:#D8E5E3; --bg-soft:#F4F9F8;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea {
  font-family:'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.block-container{ padding-top:1.2rem; padding-bottom:3rem; max-width:1180px; }
#MainMenu, footer, header[data-testid="stHeader"]{ visibility:hidden; height:0; }

/* ---------- Hero ---------- */
.vira-hero{
  background: linear-gradient(135deg, #0B4F4A 0%, #0F766E 55%, #14917F 100%);
  color:#fff; border-radius:22px; padding:44px 44px 40px; margin:14px 0 26px;
  position:relative; overflow:hidden;
}
.vira-hero:after{
  content:""; position:absolute; right:-70px; top:-70px; width:300px; height:300px;
  border-radius:50%; background:rgba(255,255,255,.07);
}
.vira-hero:before{
  content:""; position:absolute; right:90px; bottom:-110px; width:220px; height:220px;
  border-radius:50%; background:rgba(255,255,255,.06);
}
.vira-eyebrow{ letter-spacing:.14em; font-size:12px; font-weight:700; opacity:.8; text-transform:uppercase; }
.vira-hero h1{ color:#fff; font-size:48px; line-height:1.08; margin:8px 0 12px; font-weight:800; letter-spacing:-.02em; }
.vira-hero p{ color:rgba(255,255,255,.92); font-size:17px; max-width:680px; line-height:1.6; margin:0 0 20px; }
.vira-pill{
  display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
  padding:6px 14px; border-radius:999px; font-size:13px; font-weight:600; margin:0 8px 8px 0;
}

/* ---------- Kartu umum ---------- */
.v-card{
  background:#fff; border:1px solid var(--line); border-radius:16px; padding:22px 22px 20px;
  height:100%; box-shadow:0 1px 2px rgba(16,48,46,.04);
}
.v-card h3{ color:var(--ink); font-size:17px; margin:10px 0 6px; font-weight:700; }
.v-card p{ color:var(--ink-soft); font-size:14.5px; line-height:1.6; margin:0; }
.v-step{
  width:36px; height:36px; border-radius:11px; background:var(--teal-soft); color:var(--teal-dark);
  display:flex; align-items:center; justify-content:center; font-weight:800; font-size:16px;
}
.v-section-title{ color:var(--ink); font-size:26px; font-weight:800; letter-spacing:-.01em; margin:34px 0 4px; }
.v-section-sub{ color:var(--ink-soft); font-size:15px; margin:0 0 18px; }

/* ---------- Statistik ---------- */
.v-stat{
  background:#fff; border:1px solid var(--line); border-radius:14px; padding:18px; text-align:center; height:100%;
}
.v-stat b{ display:block; color:var(--teal-dark); font-size:26px; font-weight:800; }
.v-stat span{ color:var(--ink-soft); font-size:13px; }

/* ---------- Callout ---------- */
.v-callout{ border-radius:14px; padding:16px 20px; font-size:14.5px; line-height:1.6; margin:14px 0; border:1px solid; }
.v-callout.warn{ background:var(--amber-soft); border-color:#F0DCA0; color:#6B4A0E; }
.v-callout.info{ background:var(--teal-soft); border-color:#BFE1DB; color:var(--teal-dark); }
.v-callout.danger{ background:var(--coral-soft); border-color:#F3C4BA; color:#8A2A15; }
.v-callout b{ font-weight:700; }

/* ---------- Hasil deteksi ---------- */
.v-result{ border-radius:18px; padding:26px; border:1px solid; }
.v-result.pos{ background:var(--coral-soft); border-color:#F3C4BA; }
.v-result.neg{ background:var(--green-soft); border-color:#BFE3CE; }
.v-result.unk{ background:var(--amber-soft); border-color:#F0DCA0; }
.v-result .tag{ font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; opacity:.75; }
.v-result .big{ font-size:30px; font-weight:800; line-height:1.15; margin:6px 0 8px; letter-spacing:-.01em; }
.v-result.pos .big{ color:#8A2A15; } .v-result.neg .big{ color:#1F6B45; } .v-result.unk .big{ color:#7A5410; }
.v-result p{ color:var(--ink); font-size:15px; line-height:1.6; margin:0; }

.v-bar-label{ display:flex; justify-content:space-between; font-size:13.5px; font-weight:600; color:var(--ink); margin:12px 0 5px; }
.v-bar{ height:11px; background:#E6EFED; border-radius:99px; overflow:hidden; }
.v-bar > i{ display:block; height:100%; border-radius:99px; }
.v-meta{ color:var(--ink-soft); font-size:12.5px; margin-top:12px; }

/* ---------- Badge urgensi ---------- */
.v-badge{ display:inline-block; padding:4px 12px; border-radius:99px; font-size:12.5px; font-weight:700; border:1px solid; }

/* ---------- Tombol & tab ---------- */
.stButton>button, .stDownloadButton>button{ border-radius:12px; font-weight:600; }
button[data-baseweb="tab"]{ font-weight:600; }
div[data-testid="stExpander"]{ border-radius:14px !important; border:1px solid var(--line) !important; background:#fff; }
div[data-testid="stExpander"] summary p{ font-weight:600; color:var(--ink); }

/* ---------- Paksa tema terang (agar terbaca walau Streamlit/browser mode gelap) ---------- */
.stApp{ background:__BG__ !important; color:#10302E; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"]{
  background:transparent !important; color:#10302E;
}
:where(.stApp) h1, :where(.stApp) h2, :where(.stApp) h3, :where(.stApp) h4,
:where(.stApp) p, :where(.stApp) li, :where(.stApp) label, :where(.stApp) summary,
:where(.stApp) [data-testid="stCaptionContainer"], :where(.stApp) [data-testid="stMarkdownContainer"]{
  color:#10302E;
}
[data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"] > div{
  background:#F4F9F8 !important; border:1px dashed #9FC9C3 !important; border-radius:14px;
}
[data-testid="stFileUploaderDropzone"] *{ color:#10302E !important; }
[data-testid="stFileUploaderDropzone"] button{ background:#fff !important; border:1px solid #D8E5E3 !important; }
div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary{ background:#fff !important; }
button[data-baseweb="tab"]{ color:#4A6664 !important; }
button[data-baseweb="tab"][aria-selected="true"]{ color:#0F766E !important; }
code{ background:#EEF4F3 !important; color:#0B4F4A !important; }

/* ---------- Percantik: animasi, ikon, hover ---------- */
@keyframes fadeUp{ from{opacity:0; transform:translateY(10px);} to{opacity:1; transform:none;} }
.vira-hero, .v-card, .v-result, .v-stat, .v-callout{ animation:fadeUp .5s ease both; }
.v-card{ transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease; }
.v-card:hover{ transform:translateY(-4px); box-shadow:0 12px 28px rgba(15,118,110,.12); border-color:#9FD0C9; }
.v-stat{ transition:transform .18s ease; } .v-stat:hover{ transform:translateY(-3px); }
.v-icon{
  width:48px; height:48px; border-radius:14px; display:flex; align-items:center; justify-content:center;
  font-size:23px; background:linear-gradient(135deg,#E3F3F0,#CBEAE4); border:1px solid #BFE1DB;
}
.v-card.soft{ background:linear-gradient(180deg,#FFFFFF,#F7FBFA); }
.v-section-title:before{
  content:""; display:inline-block; width:6px; height:24px; border-radius:4px; margin-right:12px;
  background:linear-gradient(180deg,#14917F,#0B4F4A); vertical-align:-3px;
}
.vira-hero .vira-copy{ position:relative; z-index:2; max-width:640px; }
.vira-art{ position:absolute; right:36px; top:50%; transform:translateY(-50%); width:250px; height:250px; z-index:1; opacity:.95; }
.vira-hero h1 span{ background:linear-gradient(90deg,#FFFFFF,#A8F0E3); -webkit-background-clip:text; background-clip:text; color:transparent; }
.v-divider{ height:1px; background:linear-gradient(90deg,transparent,#CFE3E0,transparent); margin:34px 0 6px; border:0; }

/* ---------- Hasil: gauge ---------- */
.v-result-row{ display:flex; align-items:center; justify-content:space-between; gap:18px; }
.v-result-text{ flex:1; min-width:0; }
.v-gauge{ flex:0 0 auto; }

/* ---------- Penanda langkah ---------- */
.v-stephead{ display:flex; align-items:center; gap:10px; font-weight:700; color:#10302E; font-size:15px; margin:4px 0 10px; }
.v-stephead span{
  width:28px; height:28px; border-radius:50%; background:#0F766E; color:#fff; display:flex;
  align-items:center; justify-content:center; font-size:14px; font-weight:800;
}
.v-legend{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; justify-content:center; }
.v-chip{ padding:5px 12px; border-radius:99px; font-size:12.5px; font-weight:700; border:1px solid; }
.v-chip.pos{ background:#FCE9E4; border-color:#F3C4BA; color:#8A2A15; }
.v-chip.neg{ background:#E3F5EA; border-color:#BFE3CE; color:#1F6B45; }
.v-chip.unk{ background:#FFF4D6; border-color:#F0DCA0; color:#6B4A0E; }
.v-footer{ text-align:center; color:#6B8381; font-size:12.5px; margin-top:44px; padding-top:18px; border-top:1px solid #E3EEEC; }

@media (max-width: 900px){ .vira-art{ display:none; } .v-result-row{ flex-direction:column-reverse; align-items:flex-start; } }
@media (max-width: 760px){
  .vira-hero{ padding:28px 22px; } .vira-hero h1{ font-size:34px; }
}
</style>
"""
st.markdown(APP_CSS.replace("__BG__", BACKGROUNDS.get(BACKGROUND, BACKGROUNDS["mint"])), unsafe_allow_html=True)


# ============================================================
# MODEL & INFERENSI
# ============================================================
def find_model_path():
    for d in MODEL_DIRS:
        if d.is_dir():
            hits = sorted(d.glob(MODEL_GLOB))
            if hits:
                return hits[0]
    return None


def _find_class_names(obj):
    """Cari daftar nama kelas (urut indeks) di JSON, apa pun skemanya."""
    if isinstance(obj, dict):
        for key in ("class_names", "classes", "labels", "class_labels"):
            v = obj.get(key)
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v):
                return v
        for key in ("class_to_idx", "label_map"):
            v = obj.get(key)
            if isinstance(v, dict) and len(v) == 2 and all(isinstance(i, int) for i in v.values()):
                return [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])]
        v = obj.get("idx_to_class")
        if isinstance(v, dict) and len(v) == 2:
            return [v[k] for k in sorted(v, key=lambda x: int(x))]
        for v in obj.values():
            r = _find_class_names(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_class_names(v)
            if r:
                return r
    return None


@st.cache_data
def resolve_positive_index(model_dir_str):
    """Kembalikan (indeks kelas positif, sumber keterangan)."""
    import json
    f = Path(model_dir_str) / SUMMARY_FILENAME
    try:
        names = _find_class_names(json.loads(f.read_text(encoding="utf-8")))
    except Exception:
        names = None
    if names:
        low = [n.lower() for n in names]
        pos = [i for i, n in enumerate(low) if any(w in n for w in POSITIVE_WORDS) and not any(w == n or n.startswith(w) for w in NEGATIVE_WORDS)]
        if len(pos) == 1:
            return pos[0], f"dari {SUMMARY_FILENAME}: {names}"
    return FALLBACK_POSITIVE_INDEX, "nilai cadangan (daftar kelas tidak ditemukan di summary)"


@st.cache_resource(show_spinner="Memuat model VIRA…")
def load_model(path_str):
    """EfficientNet-B0 (timm), kepala: Dropout(0,4) + Linear(1280→2) — Lampiran 5."""
    import torch
    import timm

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, 2))
    try:
        state = torch.load(path_str, map_location="cpu", weights_only=True)
    except TypeError:  # torch lama tanpa argumen weights_only
        state = torch.load(path_str, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def prepare_image(file_or_image):
    """Buka citra, koreksi orientasi EXIF (foto ponsel), paksa RGB."""
    img = file_or_image if isinstance(file_or_image, Image.Image) else Image.open(file_or_image)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def preprocess(img):
    """Resize 224×224 (tanpa mempertahankan rasio) + normalisasi ImageNet — Tabel L5.1/L5.2."""
    import torch

    arr = np.asarray(img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def predict(model, img, pos_idx):
    """Kembalikan dict hasil: peluang tiap kelas + keputusan akhir."""
    import torch

    t0 = time.perf_counter()
    x = preprocess(img)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].numpy().astype(float)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    p_pos = float(probs[pos_idx])
    p_neg = float(probs[1 - pos_idx])
    top = max(p_pos, p_neg)

    if top < CONFIDENCE_THRESHOLD:
        status = "unsure"
    else:
        status = "positive" if p_pos >= p_neg else "negative"
    return {"status": status, "p_pos": p_pos, "p_neg": p_neg, "top": top, "ms": elapsed_ms}


# ============================================================
# KOMPONEN TAMPILAN
# ============================================================
def callout(kind, html):
    st.markdown(f"<div class='v-callout {kind}'>{html}</div>", unsafe_allow_html=True)


def bar(label, value, color):
    pct = max(0.0, min(1.0, value)) * 100
    st.markdown(
        f"<div class='v-bar-label'><span>{label}</span><span>{pct:.1f}%</span></div>"
        f"<div class='v-bar'><i style='width:{pct:.1f}%; background:{color};'></i></div>",
        unsafe_allow_html=True,
    )


def gauge_svg(frac, color):
    r = 52
    c = 2 * 3.14159265 * r
    d = c * max(0.0, min(1.0, frac))
    return (
        "<svg width='132' height='132' viewBox='0 0 132 132'>"
        f"<circle cx='66' cy='66' r='{r}' fill='none' stroke='rgba(16,48,46,.10)' stroke-width='12'/>"
        f"<circle cx='66' cy='66' r='{r}' fill='none' stroke='{color}' stroke-width='12' stroke-linecap='round' "
        f"stroke-dasharray='{d:.1f} {c:.1f}' transform='rotate(-90 66 66)'/>"
        f"<text x='66' y='67' text-anchor='middle' font-size='24' font-weight='800' fill='#10302E'>{frac*100:.0f}%</text>"
        "<text x='66' y='86' text-anchor='middle' font-size='11' fill='#4A6664'>keyakinan</text></svg>"
    )


def render_result(res):
    status = res["status"]
    if status == "positive":
        cls, big, color = "pos", "Terindikasi faringitis", "#D9482B"
        body = (
            "Citra menunjukkan pola yang mirip dengan citra faringitis. Ini <b>bukan diagnosis</b>. "
            "Sebaiknya periksakan diri ke dokter atau fasilitas kesehatan, terutama bila ada nyeri telan, "
            "demam, atau bercak putih di tonsil. Segera cari pertolongan bila sulit bernapas, "
            "sulit menelan air liur, atau sulit membuka mulut."
        )
    elif status == "negative":
        cls, big, color = "neg", "Tidak terindikasi faringitis", "#2F855A"
        body = (
            "Citra tidak menunjukkan pola yang mirip faringitis. Hasil ini <b>tidak menyingkirkan</b> "
            "kemungkinan infeksi. Jika keluhan nyeri tenggorokan berlanjut atau memburuk, tetap periksakan diri ke dokter."
        )
    else:
        cls, big, color = "unk", "Tidak yakin", "#B7791F"
        body = (
            f"Keyakinan model ({res['top']*100:.1f}%) di bawah ambang {CONFIDENCE_THRESHOLD*100:.0f}%, "
            "sehingga aplikasi tidak memberi label. Ulangi pengambilan foto dengan pencahayaan lebih baik "
            "dan area tenggorokan tampak jelas. Bila keluhan ada, konsultasikan ke tenaga kesehatan."
        )

    st.markdown(
        f"<div class='v-result {cls}'><div class='v-result-row'>"
        f"<div class='v-result-text'><div class='tag'>Hasil skrining</div><div class='big'>{big}</div><p>{body}</p></div>"
        f"<div class='v-gauge'>{gauge_svg(res['top'], color)}</div></div></div>",
        unsafe_allow_html=True,
    )

    bar("Faringitis", res["p_pos"], "#D9482B")
    bar("Non-faringitis", res["p_neg"], "#0F766E")
    st.markdown(
        f"<div class='v-meta'>Ambang keyakinan {CONFIDENCE_THRESHOLD:.2f} · waktu proses {res['ms']:.0f} ms "
        f"· EfficientNet-B0</div>",
        unsafe_allow_html=True,
    )


def urgency_badge(level_text):
    t = level_text.lower()
    if "tinggi" in t or "darurat" in t:
        bg, br, fg = "#FCE9E4", "#F3C4BA", "#8A2A15"
    elif "sedang" in t:
        bg, br, fg = "#FFF4D6", "#F0DCA0", "#6B4A0E"
    else:
        bg, br, fg = "#E3F5EA", "#BFE3CE", "#1F6B45"
    return f"<span class='v-badge' style='background:{bg};border-color:{br};color:{fg};'>Urgensi: {level_text}</span>"


def condition_card(c):
    u = c["urgency"].lower()
    dot = "🔴" if ("tinggi" in u or "darurat" in u) else ("🟠" if "sedang" in u else "🟢")
    with st.expander(f"{dot}  {c['name']}"):
        st.markdown(urgency_badge(c["urgency"]), unsafe_allow_html=True)
        img = c.get("image")
        if img and (BASE_DIR / img).exists():
            st.image(str(BASE_DIR / img), caption=c["name"], width=320)
        st.markdown(f"**Kondisi visual:** {c['visual']}")
        st.markdown(f"**Gejala:** {c['symptoms']}")
        st.markdown(f"**Rasa yang dirasakan:** {c['sensation']}")


def show_image(src, **kwargs):
    """st.image lebar penuh; kompatibel dengan Streamlit lama (use_column_width) dan baru (use_container_width)."""
    try:
        st.image(src, use_container_width=True, **kwargs)
    except TypeError:
        st.image(src, use_column_width=True, **kwargs)


def section_title(title, sub=None):
    st.markdown(f"<div class='v-section-title'>{title}</div>", unsafe_allow_html=True)
    if sub:
        st.markdown(f"<div class='v-section-sub'>{sub}</div>", unsafe_allow_html=True)


# Referensi edukatif 10 kondisi tenggorokan (BUKAN keluaran model — model hanya 2 kelas)
# Field "image" berisi path menuju gambar contoh kondisi.
# Silakan ganti nama file sesuai gambar yang Anda punya —
# taruh file-nya di folder Image/ (folder yang sama dengan Dashboard.png).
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


# ============================================================
# HALAMAN
# ============================================================
def card(icon, title, text, soft=False):
    return (f"<div class='v-card{' soft' if soft else ''}'><div class='v-icon'>{icon}</div>"
            f"<h3>{title}</h3><p>{text}</p></div>")


def stat(value, label, icon):
    return f"<div class='v-stat'><div style='font-size:22px;'>{icon}</div><b>{value}</b><span>{label}</span></div>"


HERO_ART = (
    "<svg class='vira-art' viewBox='0 0 240 240' fill='none'>"
    "<circle cx='120' cy='120' r='104' stroke='white' stroke-opacity='.18' stroke-width='1.5'/>"
    "<circle cx='120' cy='120' r='76' stroke='white' stroke-opacity='.22' stroke-width='1.5' stroke-dasharray='4 6'/>"
    "<circle cx='120' cy='120' r='46' fill='white' fill-opacity='.10' stroke='white' stroke-opacity='.35' stroke-width='1.5'/>"
    "<path d='M48 78V56a8 8 0 0 1 8-8h22M192 78V56a8 8 0 0 0-8-8h-22M48 162v22a8 8 0 0 0 8 8h22M192 162v22a8 8 0 0 1-8 8h-22' "
    "stroke='white' stroke-width='4' stroke-linecap='round'/>"
    "<path d='M62 122h34l12-30 20 62 16-46 8 14h26' stroke='#A8F0E3' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)


def page_home():
    st.markdown(
        "<div class='vira-hero'>" + HERO_ART +
        "<div class='vira-copy'>"
        "<div class='vira-eyebrow'>Skrining awal berbasis AI</div>"
        "<h1><span>VIRA</span></h1>"
        "<p><b>Vision-based Identification and Risk Assessment</b> — foto tenggorokan dari kamera ponsel, "
        "dianalisis oleh model deep learning untuk membantu mengenali tanda faringitis lebih awal.</p>"
        "<span class='vira-pill'>📱 Cukup peramban &amp; kamera</span>"
        "<span class='vira-pill'>⚡ Ringan, jalan di CPU</span>"
        "<span class='vira-pill'>🔎 Hasil transparan</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    callout("info", "👉 Buka tab <b>Deteksi</b> di menu atas untuk mulai skrining, atau tab <b>Kondisi</b> untuk membaca referensi edukatif.")

    dash = BASE_DIR / "Image" / "Dashboard.png"
    if dash.exists():
        show_image(str(dash))

    section_title("Mengapa VIRA?", "Faringitis sangat umum, tetapi pemeriksaan objektifnya tidak selalu mudah dijangkau.")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown(card("👁️", "Pemeriksaan visual subjektif",
                     "Penilaian tenggorokan secara visual bergantung pada pemeriksa, dan akurasi klinisi untuk "
                     "faringitis streptokokus hanya sedikit di atas 50%."), unsafe_allow_html=True)
    c2.markdown(card("🧪", "Uji lab sulit dijangkau",
                     "Kultur tenggorokan dan uji antigen cepat sering tidak tersedia di daerah dengan "
                     "fasilitas kesehatan terbatas."), unsafe_allow_html=True)
    c3.markdown(card("💊", "Antibiotik tak perlu",
                     "Sekitar 90% kasus disebabkan virus, namun antibiotik masih sering diresepkan tanpa perlu "
                     "dan mempercepat resistensi antimikroba."), unsafe_allow_html=True)

    section_title("Cara kerja", "Tiga langkah, tanpa memasang aplikasi.")
    s1, s2, s3 = st.columns(3, gap="medium")
    s1.markdown(card("📸", "1 · Foto atau unggah",
                     "Ambil foto rongga mulut–tenggorokan dengan kamera ponsel, atau unggah foto yang sudah ada.", True),
                unsafe_allow_html=True)
    s2.markdown(card("🧠", "2 · Analisis model",
                     "EfficientNet-B0 menghitung peluang <i>faringitis</i> dan <i>non-faringitis</i> dari citra.", True),
                unsafe_allow_html=True)
    s3.markdown(card("✅", "3 · Hasil &amp; langkah lanjut",
                     "Anda mendapat hasil beserta peluangnya. Bila model ragu, aplikasi jujur menjawab "
                     "<b>“tidak yakin”</b> dan meminta foto ulang.", True), unsafe_allow_html=True)

    section_title("Di balik layar")
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.markdown(stat("EfficientNet-B0", "transfer learning ImageNet", "🧬"), unsafe_allow_html=True)
    k2.markdown(stat("5,3 jt", "parameter, ringan di CPU", "🪶"), unsafe_allow_html=True)
    k3.markdown(stat("≈ 38 ms", "per citra (CPU 4 core)", "⚡"), unsafe_allow_html=True)
    k4.markdown(stat(f"{CONFIDENCE_THRESHOLD:.2f}", "ambang keyakinan “tidak yakin”", "🎯"), unsafe_allow_html=True)

    section_title("Kejujuran soal kinerja")
    callout(
        "warn",
        "<b>Hasil awal, belum tervalidasi klinis.</b> Model dilatih pada 268 citra dari satu dataset publik. "
        "Pada audit duplikasi, 69 dari 80 citra pharyngitis uji ternyata berkembar dengan citra latih, sehingga akurasi "
        "uji 97,5% terlalu optimistis. Pada subset tanpa citra berkembar, akurasi 96,25% dengan hanya 11 citra "
        "pharyngitis independen, sehingga sensitivitas belum dapat disimpulkan. Perlu pembagian data berbasis pasien "
        "dan validasi eksternal.",
    )
    callout(
        "danger",
        "<b>Bukan alat diagnosis.</b> VIRA adalah alat bantu skrining awal. Hasilnya tidak menggantikan pemeriksaan dokter. "
        "Segera cari pertolongan medis bila gejala berat, memburuk cepat, atau disertai kesulitan bernapas atau menelan.",
    )


def page_detect():
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Skrining Faringitis</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='v-section-sub'>Unggah atau potret foto tenggorokan. Model akan menilai apakah citra terindikasi faringitis.</div>",
        unsafe_allow_html=True,
    )

    model_path = find_model_path()
    if model_path is None:
        callout(
            "danger",
            "<b>File model tidak ditemukan.</b> Letakkan <code>pharyngitis_effnet_final.pth</code> di folder "
            "<code>New/</code> di samping <code>app.py</code>, lalu muat ulang halaman.",
        )
        return
    try:
        model = load_model(str(model_path))
        pos_idx, pos_src = resolve_positive_index(str(model_path.parent))
    except ModuleNotFoundError as e:
        callout("danger", f"<b>Library belum terpasang:</b> <code>{e.name}</code>. Jalankan <code>pip install -r requirements.txt</code>.")
        return
    except Exception as e:  # bobot tidak cocok, file rusak, dll.
        callout("danger", f"<b>Model gagal dimuat.</b> <code>{type(e).__name__}: {e}</code>")
        return

    with st.expander("📸 Tips foto yang baik"):
        st.markdown(
            "- Buka mulut lebar dan ucapkan “aaa”; tenggorokan dan tonsil harus tampak jelas.\n"
            "- Gunakan cahaya terang dan merata (senter ponsel boleh), hindari bayangan dan blur.\n"
            "- Dekatkan kamera secukupnya sehingga rongga mulut memenuhi sebagian besar gambar.\n"
            "- Hanya foto tenggorokan. Model **tidak dapat mengenali** foto yang bukan tenggorokan "
            "dan tetap akan memberi hasil."
        )

    left, right = st.columns([1, 1], gap="large")
    img = None

    with left:
        st.markdown("<div class='v-stephead'><span>1</span>Masukkan foto</div>", unsafe_allow_html=True)
        tab_up, tab_cam = st.tabs(["⬆️ Unggah foto", "📷 Kamera"])
        with tab_up:
            up = st.file_uploader(
                "Pilih foto tenggorokan (JPG/PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
            )
            if up is not None:
                if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f"Ukuran berkas melebihi {MAX_UPLOAD_MB} MB.")
                else:
                    try:
                        img = prepare_image(up)
                    except (UnidentifiedImageError, OSError):
                        st.error("Berkas tidak dapat dibaca sebagai citra. Unggah JPG atau PNG yang valid.")
        with tab_cam:
            shot = st.camera_input("Ambil foto", label_visibility="collapsed")
            if shot is not None:
                try:
                    img = prepare_image(shot)
                except (UnidentifiedImageError, OSError):
                    st.error("Foto dari kamera tidak dapat dibaca. Coba ulangi.")

        if img is not None:
            show_image(img, caption="Citra yang dianalisis")

    with right:
        st.markdown("<div class='v-stephead'><span>2</span>Lihat hasil</div>", unsafe_allow_html=True)
        if img is None:
            st.markdown(
                "<div class='v-card' style='text-align:center; padding:48px 24px;'>"
                "<div style='font-size:42px;'>🩺</div><h3>Menunggu foto</h3>"
                "<p>Hasil skrining akan muncul di sini setelah Anda mengunggah atau memotret foto tenggorokan.</p>"
                "<div class='v-legend'><span class='v-chip pos'>Terindikasi</span><span class='v-chip neg'>Tidak terindikasi</span>"
                "<span class='v-chip unk'>Tidak yakin</span></div></div>",
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Menganalisis citra…"):
                try:
                    res = predict(model, img, pos_idx)
                except Exception as e:
                    st.error(f"Analisis gagal: {type(e).__name__}: {e}")
                    return
            render_result(res)

    st.caption(f"Kelas positif (faringitis) = indeks {pos_idx} · {pos_src} · model: {model_path.name}")
    st.markdown("<br>", unsafe_allow_html=True)
    callout(
        "info",
        "<b>Privasi:</b> foto diproses di memori selama sesi dan tidak disimpan oleh aplikasi ini. "
        "<b>Catatan:</b> VIRA tidak membedakan faringitis bakterial dan viral, serta belum memiliki "
        "pemeriksa citra non-tenggorokan.",
    )


def page_conditions():
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Kondisi Tenggorokan</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='v-section-sub'>Referensi edukatif tentang 10 kondisi tenggorokan. "
        "Panduan ini <b>terpisah dari model</b>: model VIRA hanya membedakan dua kelas "
        "(faringitis vs non-faringitis), bukan 10 kondisi ini.</div>",
        unsafe_allow_html=True,
    )

    level = st.radio(
        "Filter urgensi", ["Semua", "Rendah", "Sedang", "Tinggi / Darurat"], horizontal=True, label_visibility="collapsed"
    )

    def match(u):
        u = u.lower()
        if level == "Semua":
            return True
        if level == "Tinggi / Darurat":
            return "tinggi" in u
        if level == "Sedang":
            return "sedang" in u
        return "rendah" in u

    items = [c for c in PHARYNGITIS_CONDITIONS if match(c["urgency"])]
    st.caption(f"Menampilkan {len(items)} dari {len(PHARYNGITIS_CONDITIONS)} kondisi. "
               "Kondisi dengan rentang “Rendah–Sedang” muncul pada filter Rendah dan Sedang.")
    col_a, col_b = st.columns(2, gap="medium")
    for i, c in enumerate(items):
        with (col_a if i % 2 == 0 else col_b):
            condition_card(c)

    callout(
        "danger",
        "⚠ Informasi ini bersifat edukatif dan bukan pengganti diagnosis dokter. Jika gejala berat, memburuk cepat, "
        "atau disertai kesulitan bernapas/menelan, segera cari pertolongan medis.",
    )


def page_faq():
    st.markdown("<div class='v-section-title' style='margin-top:10px;'>Pertanyaan Umum</div>", unsafe_allow_html=True)
    st.markdown("<div class='v-section-sub'>Seputar VIRA, cara membaca hasil, dan batasannya.</div>", unsafe_allow_html=True)

    with st.expander("Apa itu VIRA dan apa fungsinya?"):
        st.write(
            "VIRA (Vision-based Identification and Risk Assessment) adalah sistem skrining awal berbasis web yang "
            "mengklasifikasikan foto tenggorokan menggunakan EfficientNet-B0 menjadi **terindikasi faringitis** atau "
            "**tidak terindikasi faringitis**. Tujuannya membantu masyarakat mengenali tanda awal, bukan menggantikan dokter."
        )
    with st.expander("Apa arti hasil “Tidak yakin”?"):
        st.write(
            f"Jika peluang tertinggi model di bawah {CONFIDENCE_THRESHOLD:.2f}, aplikasi sengaja tidak memberi label "
            "dan meminta foto ulang. Pada pengujian, penolakan citra ragu-ragu ini menaikkan akurasi pada citra yang "
            "diterima, tetapi bukan berarti kemampuan model membaik: citra sulit hanya tidak dinilai."
        )
    with st.expander("Seberapa akurat VIRA?"):
        st.write(
            "Pada 160 citra uji, akurasi 97,5%. Namun audit menemukan banyak citra uji berkembar dengan citra latih, sehingga "
            "angka itu terlalu optimistis. Pada subset tanpa citra berkembar (80 citra), akurasi 96,25%. Karena citra "
            "pharyngitis independen hanya 11, sensitivitas belum dapat disimpulkan. Validasi eksternal masih diperlukan."
        )
    with st.expander("Apakah hasilnya bisa dijadikan diagnosis?"):
        st.write(
            "Tidak. Hasil bersifat skrining awal dan edukatif. Diagnosis dan penanganan memerlukan pemeriksaan dokter, "
            "terutama bila gejala berat atau berlangsung lama."
        )
    with st.expander("Apakah VIRA membedakan faringitis viral dan bakterial?"):
        st.write(
            "Belum. Model hanya dua kelas (pharyngitis vs non-pharyngitis). Halaman *Kondisi* memuat informasi edukatif "
            "tentang berbagai kondisi tenggorokan, tetapi model tidak mengklasifikasikannya."
        )
    with st.expander("Foto seperti apa yang cocok?"):
        st.write(
            "Foto tenggorokan dengan mulut terbuka lebar, pencahayaan terang dan merata, fokus tajam. "
            "Model belum punya pemeriksa citra non-tenggorokan, sehingga foto lain (wajah, benda, dsb.) tetap "
            "diberi hasil yang tidak bermakna."
        )
    with st.expander("Apakah foto saya disimpan?"):
        st.write("Aplikasi ini memproses foto di memori selama sesi dan tidak menyimpannya ke disk atau basis data.")
    with st.expander("Bagaimana cara menggunakan VIRA?"):
        st.write(
            "1. Buka halaman **Deteksi**.\n"
            "2. Unggah foto atau gunakan kamera.\n"
            "3. Baca hasil dan peluangnya.\n"
            "4. Bila terindikasi atau gejala berat, hubungi tenaga kesehatan."
        )


# ============================================================
# MAIN
# ============================================================
def main():
    pages = ["Home", "Deteksi", "Kondisi", "QnA"]

    selected = option_menu(
        menu_title=None,
        options=pages,
        icons=["house-fill", "camera-fill", "journal-medical", "question-circle-fill"],
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {"padding": "6px", "background-color": "#FFFFFF", "border": "1px solid #D8E5E3",
                          "border-radius": "16px"},
            "icon": {"color": "#0F766E", "font-size": "16px"},
            "nav-link": {"font-size": "15px", "font-weight": "600", "color": "#10302E", "border-radius": "12px",
                         "margin": "0 3px", "--hover-color": "#E3F3F0"},
            "nav-link-selected": {"background-color": "#0F766E", "color": "#FFFFFF"},
        },
    )

    if selected == "Home":
        page_home()
    elif selected == "Deteksi":
        page_detect()
    elif selected == "Kondisi":
        page_conditions()
    else:
        page_faq()

    st.markdown(
        "<div class='v-footer'>VIRA · KATALIS Vol. 2 · Universitas Telkom<br>"
        "Alat bantu skrining, bukan alat diagnosis</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()