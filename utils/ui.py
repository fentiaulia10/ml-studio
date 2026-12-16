"""Komponen tampilan bersama (gaya dashboard)"""
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PRIMARY = "#6C4DF6"

# Skala warna untuk heatmap (confusion matrix), serasi dengan tema
SEQ_SCALE = ["#F6F4FF", "#D9CFFD", "#A893FA", "#7B5CF6", "#4A2BB3"]

CHART_COLORS = ["#7B5CF6", "#3B82F6", "#F43F5E", "#FB923C", "#14B8A6", "#EC4899", "#FACC15", "#64748B"]

# Template grafik Plotly: latar transparen (menyatu dengan kartu putih), font & warna tema
pio.templates["mlstudio"] = go.layout.Template(layout=dict(
    font=dict(family="Nunito, sans-serif", color="#2B2F42", size=13),
    title=dict(font=dict(size=15, color="#2B2F42"), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=CHART_COLORS,
    xaxis=dict(gridcolor="#EEECF7", zerolinecolor="#E2DEF3", linecolor="#E2DEF3"),
    yaxis=dict(gridcolor="#EEECF7", zerolinecolor="#E2DEF3", linecolor="#E2DEF3"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(font_family="Nunito, sans-serif"),
    margin=dict(t=50, l=10, r=10, b=10),
))
pio.templates.default = "plotly_white+mlstudio"
px.defaults.template = "plotly_white+mlstudio"
px.defaults.color_discrete_sequence = CHART_COLORS

# Pasangan warna gradasi kartu statistik (dipakai bergiliran)
GRADIENTS = [
    ("#9F7AEA", "#7B5CF6"),  # ungu
    ("#3B5BDB", "#4C9AFF"),  # biru
    ("#F05A6A", "#FF8A80"),  # merah koral
    ("#F7873F", "#FFB347"),  # oranye
    ("#0EA5A4", "#34D3B4"),  # hijau toska
    ("#DB4FA0", "#F78FC6"),  # merah muda
]

# Ikon default untuk metrik yang sering muncul (nama ikon Material Symbols)
METRIC_ICONS = {
    "Accuracy": "verified", "Precision": "my_location", "Recall": "replay",
    "F1-score": "balance", "ROC AUC": "show_chart",
    "MAE": "straighten", "RMSE": "square_foot", "R²": "insights",
    "Jumlah cluster": "workspaces", "Titik noise": "scatter_plot",
    "Silhouette": "join_inner", "Davies-Bouldin": "compress", "Calinski-Harabasz": "expand",
    "Observasi": "table_rows", "Variabel": "view_column",
    "Missing values": "help_center", "Baris duplikat": "content_copy",
    "Model terbaik": "emoji_events", "Data training": "model_training", "Data testing": "fact_check",
    "FPC": "blur_on", "Partition Entropy": "grain", "AIC": "functions", "BIC": "calculate",
}


def inject_css():
    st.markdown(
        f"""
        <style>
        /* ---------- Sidebar ungu bergradasi ---------- */
        [data-testid="stSidebar"] > div:first-child {{
            background: linear-gradient(180deg, #7B5CFA 0%, #5B3FE0 100%);
        }}
        [data-testid="stSidebarNav"] a {{ border-radius: 0.7rem; margin: 2px 0; }}
        [data-testid="stSidebarNav"] a span {{ color: rgba(255,255,255,0.85) !important; }}
        [data-testid="stSidebarNav"] a:hover {{ background: rgba(255,255,255,0.12); }}
        [data-testid="stSidebarNav"] a[aria-current="page"] {{ background: #FFFFFF; }}
        [data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: {PRIMARY} !important; font-weight: 700; }}
        [data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255,255,255,0.2); }}
        [data-testid="stNavSectionHeader"] {{ color: rgba(255,255,255,0.6) !important; }}

        /* ---------- Kartu putih ---------- */
        div[class*="st-key-card_"] {{
            background: #FFFFFF;
            border-radius: 1.1rem;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 4px 24px rgba(76, 61, 160, 0.07);
        }}

        /* ---------- Kartu statistik gradasi ---------- */
        .stat-grid {{
            display: grid; gap: 1rem; margin: 0.2rem 0 1rem 0;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        }}
        .stat-card {{
            border-radius: 1.1rem; padding: 1.1rem 1.2rem; color: #FFFFFF;
            display: flex; align-items: center; gap: 0.9rem;
            box-shadow: 0 8px 20px rgba(76, 61, 160, 0.18);
        }}
        .stat-icon {{
            flex: 0 0 auto; width: 46px; height: 46px; border-radius: 50%;
            background: rgba(255,255,255,0.22);
            display: flex; align-items: center; justify-content: center;
            font-family: 'Material Symbols Rounded'; font-size: 24px;
        }}
        .stat-text  {{ min-width: 0; flex: 1 1 auto; }}
        .stat-value {{ font-size: 1.45rem; font-weight: 800; line-height: 1.15;
                       white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .stat-value.long {{ font-size: 1.15rem; }}
        .stat-label {{ font-size: 0.82rem; opacity: 0.9; line-height: 1.3; }}

        /* ---------- Judul halaman ---------- */
        .page-sub {{ color: #8A8FA8; margin-top: -0.8rem; margin-bottom: 0.6rem; }}
        .card-title {{ font-weight: 800; font-size: 1.05rem; margin-bottom: 0.1rem; }}
        .card-sub {{ color: #8A8FA8; font-size: 0.85rem; margin-bottom: 0.4rem; }}

        /* ---------- Tombol utama bergradasi ---------- */
        .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{
            background: linear-gradient(135deg, #8B6CFA 0%, #6C4DF6 100%);
            border: none; font-weight: 700;
            box-shadow: 0 6px 14px rgba(108, 77, 246, 0.3);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str):
    st.title(title)
    st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)


def card(key: str):
    """Kartu putih berbayang. Pakai: `with card("pengaturan"): ...` (key harus unik per halaman)."""
    return st.container(key=f"card_{key}")


def card_title(title: str, subtitle: str | None = None):
    html = f"<div class='card-title'>{title}</div>"
    if subtitle:
        html += f"<div class='card-sub'>{subtitle}</div>"
    st.markdown(html, unsafe_allow_html=True)


def _fmt(val) -> str:
    if isinstance(val, float) or type(val).__name__.startswith("float"):
        v = float(val)
        if abs(v) < 1000:
            return f"{v:.4f}"
        if abs(v) < 100_000:
            return f"{v:.1f}"
        if abs(v) < 1_000_000:
            return f"{v:.0f}"
        return f"{v:.3g}"
    if isinstance(val, int) or type(val).__name__.startswith("int"):
        return f"{int(val):,}".replace(",", ".")
    return str(val)


def stat_cards(items: list[tuple[str, object, str]]):
    """items: daftar (label, nilai, nama_ikon_material)."""
    html = "<div class='stat-grid'>"
    for i, (label, value, icon) in enumerate(items):
        c1, c2 = GRADIENTS[i % len(GRADIENTS)]
        text = _fmt(value)
        long = " long" if len(text) > 7 else ""
        html += (
            f"<div class='stat-card' style='background:linear-gradient(135deg,{c1},{c2})'>"
            f"<div class='stat-icon'>{icon}</div>"
            f"<div class='stat-text'><div class='stat-value{long}' title='{text}'>{text}</div>"
            f"<div class='stat-label'>{label}</div></div></div>"
        )
    st.markdown(html + "</div>", unsafe_allow_html=True)


def metric_row(metrics: dict):
    """Tampilkan dict {nama_metrik: nilai} sebagai kartu statistik gradasi."""
    stat_cards([(k, v, METRIC_ICONS.get(k, "analytics")) for k, v in metrics.items()])


def sidebar_status():
    """Kotak status dataset di sidebar."""
    df = st.session_state.get("df")
    if df is not None:
        body = (f"<b>{st.session_state.df_name}</b><br>"
                f"{df.shape[0]:,} baris × {df.shape[1]} kolom").replace(",", ".")
        icon = "database"
    else:
        body = "Belum ada dataset.<br>Buka <b>Upload Data</b>."
        icon = "info"
    st.sidebar.markdown(
        "<div style='background:rgba(255,255,255,0.14);border-radius:0.9rem;"
        "padding:0.9rem 1rem;font-size:0.85rem;line-height:1.5;word-break:break-all'>"
        f"<span style=\"font-family:'Material Symbols Rounded';font-size:20px;vertical-align:-4px\">{icon}</span> "
        f"<span style='opacity:0.75'>Dataset aktif</span><br>{body}</div>",
        unsafe_allow_html=True,
    )

