import streamlit as st

from utils.ui import card, card_title, stat_cards

# ======================= DATA KELOMPOK (GANTI) =======================
ANGGOTA = [
    {"nama": "Erlinda Anggi Nadia", "nim": "24031030008", "peran": "Upload & Preprocessing"},
    {"nama": "Fenti Auliasari", "nim": "24031030019", "peran": "Integrator & Deployment"},
    {"nama": "Venusee Divaluna Rehanawisti", "nim": "24031030025", "peran": "Results & Testing"},
    {"nama": "Chealsea Mumtama Azzahra", "nim": "24031030033", "peran": "Supervised Learning"},
    {"nama": "Nasywa Nazala Maysan", "nim": "24031030047", "peran": "Unsupervised Learning"},  
]

st.markdown(
    """
    <style>
    .st-key-hero {
        background: linear-gradient(120deg, #6C4DF6 0%, #8B6CFA 55%, #A78BFA 100%);
        border-radius: 1.3rem; padding: 2.4rem 2.8rem 2.2rem 2.8rem;
        position: relative; overflow: hidden;
        box-shadow: 0 12px 30px rgba(108, 77, 246, 0.25);
    }
    .st-key-hero::after {
        content: ""; position: absolute; right: -60px; top: -90px;
        width: 300px; height: 300px; border-radius: 50%;
        background: rgba(255,255,255,0.10);
        box-shadow: -170px 200px 0 -50px rgba(255,255,255,0.08);
    }
    .hero-eyebrow { color: #E4DDFE; font-weight: 700; font-size: 0.78rem;
                    letter-spacing: 0.1em; text-transform: uppercase; }
    .hero-title   { color: #FFFFFF; font-size: 2.8rem; font-weight: 800;
                    line-height: 1.1; margin: 0.35rem 0 0.6rem 0; }
    .hero-sub     { color: #F1EDFF; font-size: 1.05rem; max-width: 600px; line-height: 1.6; }
    .st-key-hero button {
        background: #FFFFFF !important; color: #6C4DF6 !important; border: none !important;
        font-weight: 800; padding: 0.5rem 1.5rem; box-shadow: 0 6px 16px rgba(40,20,120,0.25);
    }
    .st-key-hero .stButton { position: relative; z-index: 1; }

    .avatar {
        width: 58px; height: 58px; border-radius: 50%; margin: 0.2rem auto 0.7rem auto;
        display: flex; align-items: center; justify-content: center;
        font-weight: 800; font-size: 1.1rem; color: #FFFFFF;
    }
    .member-name { text-align: center; font-weight: 700; }
    .member-nim  { text-align: center; color: #8A8FA8; font-size: 0.85rem; }
    .member-role { text-align: center; margin: 0.6rem 0 0.2rem 0; }
    .member-role span {
        background: #F1EFFC; color: #6C4DF6; font-size: 0.75rem; font-weight: 700;
        padding: 0.25rem 0.7rem; border-radius: 999px;
        display: inline-block; line-height: 1.35;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ======================= HERO =======================
with st.container(key="hero"):
    st.markdown(
        "<div class='hero-eyebrow'>Machine Learning Model Deployment</div>"
        "<div class='hero-title'>ML Studio</div>"
        "<div class='hero-sub'>Prediksi regresi dengan Supervised Learning dan pengelompokan "
        "data dengan Unsupervised Learning. Unggah dataset CSV, pilih algoritma, "
        "dan lihat hasilnya secara interaktif.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("Mulai Analisis  →"):
        st.switch_page("views/upload.py")

st.write("")

# ======================= RINGKASAN =======================
stat_cards([
    ("Algoritma supervised", 2, "model_training"),
    ("Algoritma unsupervised", 2, "bubble_chart"),
    ("Ukuran file maksimal", "5 MB", "upload_file"),
    ("Baris × kolom maksimal", "5.000 × 30", "table_chart"),
])

# ======================= MODUL & ANGGOTA =======================
left, right = st.columns([1, 2.6], gap="medium")

with left, card("modul"):
    card_title("Modul analisis", "Ikuti urutan langkah berikut")
    st.page_link("views/upload.py", label="1 · Upload Data", icon=":material/upload_file:")
    st.page_link("views/supervised.py", label="2 · Supervised Learning", icon=":material/target:")
    st.page_link("views/clustering.py", label="3 · Unsupervised Learning", icon=":material/bubble_chart:")
    st.page_link("views/results.py", label="4 · Results", icon=":material/summarize:")

with right, card("anggota"):
    card_title("Anggota kelompok", "Pembagian tugas pengembangan aplikasi")
    AVATAR_COLORS = ["#7B5CF6", "#3B82F6", "#F05A6A", "#F7873F", "#0EA5A4"]

    def initials(name: str) -> str:
        parts = [p for p in name.split() if p[0].isalpha()]
        return "".join(p[0] for p in parts[:2]).upper() or "?"

    cols = st.columns(len(ANGGOTA))
    for i, (col, a) in enumerate(zip(cols, ANGGOTA)):
        col.markdown(
            f"<div class='avatar' style='background:{AVATAR_COLORS[i % len(AVATAR_COLORS)]}'>"
            f"{initials(a['nama'])}</div>"
            f"<div class='member-name'>{a['nama']}</div>"
            f"<div class='member-nim'>{a['nim']}</div>"
            f"<div class='member-role'><span>{a['peran']}</span></div>",
            unsafe_allow_html=True,
        )
