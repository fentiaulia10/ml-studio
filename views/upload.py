"""Halaman Upload Data dan Preprocessing"""
import plotly.express as px
import streamlit as st

from utils.data import (
    MAX_COLS, MAX_FILE_MB, SAMPLE_DATASETS,
    column_summary, load_and_validate_csv, load_sample,
)
from utils.preprocessing import (
    ENCODING_METHODS, MISSING_METHODS, SCALING_METHODS,
    encode_categorical, handle_duplicates, handle_missing_values, scale_features,
)
from utils.ui import card, card_title, metric_row, page_header

page_header(
    "Upload Data",
    f"Langkah 1 · Format CSV, maks {MAX_FILE_MB} MB, 5.000 baris, dan {MAX_COLS} kolom",
)

if msg := st.session_state.pop("toast_msg", None):
    st.toast(msg, icon=":material/check_circle:")


def set_dataset(df, name):
    """Simpan dataset baru. Hasil preprocessing lama dihapus karena tidak berlaku lagi."""
    st.session_state.original_data = df.copy()
    st.session_state.processed_data = None
    st.session_state.pop("preprocessing_info", None)
    st.session_state.df = df
    st.session_state.df_name = name
    st.session_state.toast_msg = f"Dataset {name} dimuat"
    st.rerun()  # muat ulang agar status dataset di sidebar ikut diperbarui


original = st.session_state.original_data

if original is not None:
    metric_row({
        "Observasi": original.shape[0],
        "Variabel": original.shape[1],
        "Missing values": int(original.isnull().sum().sum()),
        "Baris duplikat": int(original.duplicated().sum()),
    })

left, right = st.columns([1, 2.3], gap="medium")

# ======================= SUMBER DATA =======================
with left:
    with card("sumber"):
        card_title("Sumber data", "Unggah file sendiri atau pakai dataset contoh")
        tab_upload, tab_sample = st.tabs(["Unggah file", "Dataset contoh"])

        with tab_upload:
            sep_label = st.selectbox("Separator", ["Otomatis", "Koma (,)", "Titik koma (;)", "Tab"])
            sep = {"Otomatis": None, "Koma (,)": ",", "Titik koma (;)": ";", "Tab": "\t"}[sep_label]
            uploaded_file = st.file_uploader("Pilih dataset CSV", type=["csv"],
                                             help=f"Ukuran maksimal {MAX_FILE_MB} MB.")
            if uploaded_file is not None:
                upload_id = f"{uploaded_file.file_id}|{sep}"
                if st.session_state.get("last_upload_id") != upload_id:
                    df_new, error = load_and_validate_csv(uploaded_file, sep)
                    if error:
                        st.error(error)
                    else:
                        st.session_state.last_upload_id = upload_id
                        set_dataset(df_new, uploaded_file.name)

        with tab_sample:
            st.markdown("**Concrete Compressive Strength**")
            st.caption("UCI Machine Learning Repository · 1.030 baris · 9 variabel numerik. "
                       "Target: kuat tekan beton (MPa).")
            if st.button("Gunakan dataset ini", type="primary", width="stretch"):
                fname = SAMPLE_DATASETS["Concrete Compressive Strength"]
                set_dataset(load_sample(fname), fname)

    if original is not None:
        with card("komposisi"):
            card_title("Komposisi kolom", "Jumlah kolom per tipe data")
            n_num = len(original.select_dtypes("number").columns)
            fig = px.pie(names=["Numerik", "Kategorik"],
                         values=[n_num, original.shape[1] - n_num], hole=0.68)
            fig.update_traces(textinfo="value", textfont_size=14)
            fig.update_layout(height=250, margin=dict(t=10, b=10, l=10, r=10),
                              legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
            st.plotly_chart(fig, width="stretch", theme=None)

# ======================= INFORMASI DATASET =======================
with right:
    with card("ringkasan"):
        if original is None:
            card_title("Informasi dataset")
            st.info("Silakan unggah dataset atau pilih dataset contoh untuk memulai.",
                    icon=":material/upload_file:")
            st.stop()

        card_title(st.session_state.df_name, "Preview dan informasi dasar dataset asli")
        t_prev, t_info, t_stat, t_miss = st.tabs(
            ["Preview", "Tipe data", "Statistik deskriptif", "Missing values"])
        with t_prev:
            st.dataframe(original.head(10), width="stretch")
        with t_info:
            st.dataframe(column_summary(original), width="stretch", hide_index=True)
        with t_stat:
            st.dataframe(original.describe(include="all").T, width="stretch")
        with t_miss:
            miss = original.isnull().sum()
            miss = miss[miss > 0].sort_values(ascending=False)
            if miss.empty:
                st.success("Tidak ada missing values.")
            else:
                fig = px.bar(x=miss.index, y=miss.values,
                             labels={"x": "Kolom", "y": "Jumlah missing"})
                st.plotly_chart(fig, width="stretch", theme=None)

    # ======================= PREPROCESSING =======================
    with card("preprocessing"):
        card_title("Data preprocessing",
                   "Opsional. Hasilnya dipakai sebagai dataset aktif untuk analisis berikutnya")

        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.markdown("**1. Missing values**")
            missing_method = st.selectbox("Metode penanganan missing values", MISSING_METHODS)

            st.markdown("**2. Data duplikat**")
            remove_duplicates = st.checkbox(
                f"Hapus baris duplikat ({int(original.duplicated().sum())} baris)")

        with p2:
            st.markdown("**3. Encoding variabel kategorik**")
            categorical_columns = original.select_dtypes(
                include=["object", "category", "string"]).columns.tolist()
            if categorical_columns:
                encoding_method = st.selectbox("Metode encoding", ENCODING_METHODS)
                selected_columns = st.multiselect("Variabel kategorik yang di-encode",
                                                  categorical_columns, default=categorical_columns)
            else:
                encoding_method, selected_columns = "Tidak Ada Perubahan", []
                st.caption("Tidak ada variabel kategorik. Encoding tidak diperlukan.")

            st.markdown("**4. Feature scaling**")
            numeric_columns = original.select_dtypes(include="number").columns.tolist()
            scaling_method = st.selectbox("Metode scaling", SCALING_METHODS)
            selected_scaling_columns = []
            if scaling_method != "Tidak Ada Scaling":
                selected_scaling_columns = st.multiselect(
                    "Variabel numerik yang di-scaling", numeric_columns,
                    help="Jangan pilih kolom yang akan dijadikan target supervised learning.")
                st.caption("Model Random Forest dan AdaBoost tidak memerlukan scaling. "
                           "Halaman Clustering melakukan standardisasi sendiri.")

        b1, b2 = st.columns(2)
        if b1.button("Terapkan preprocessing", type="primary", width="stretch"):
            processed_df = handle_missing_values(original, missing_method)
            processed_df, duplicate_count = handle_duplicates(processed_df, remove_duplicates)
            processed_df = encode_categorical(processed_df, encoding_method, selected_columns)
            processed_df = scale_features(processed_df, scaling_method, selected_scaling_columns)

            st.session_state.processed_data = processed_df
            st.session_state.df = processed_df
            st.session_state.preprocessing_info = {
                "missing_method": missing_method,
                "duplicate_count": duplicate_count,
                "duplicates_removed": remove_duplicates,
                "encoding_method": encoding_method,
                "encoded_columns": selected_columns,
                "scaling_method": scaling_method,
                "scaled_columns": selected_scaling_columns,
            }
            st.session_state.toast_msg = "Preprocessing berhasil diterapkan"
            st.rerun()
        if st.session_state.processed_data is not None and b2.button(
                "Kembalikan ke data asli", width="stretch"):
            st.session_state.processed_data = None
            st.session_state.pop("preprocessing_info", None)
            st.session_state.df = original
            st.rerun()

    # ======================= HASIL PREPROCESSING =======================
    processed = st.session_state.processed_data
    if processed is not None:
        with card("hasil_prep"):
            info = st.session_state.preprocessing_info
            card_title(
                "Dataset hasil preprocessing (dataset aktif)",
                f"Missing: {info['missing_method']} · duplikat dihapus: "
                f"{'ya' if info['duplicates_removed'] else 'tidak'} · encoding: "
                f"{info['encoding_method']} · scaling: {info['scaling_method']}",
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Observasi", processed.shape[0], border=True)
            c2.metric("Variabel", processed.shape[1], border=True)
            c3.metric("Missing values", int(processed.isnull().sum().sum()), border=True)
            st.dataframe(processed, width="stretch", height=280)
            st.download_button(
                "Download dataset hasil preprocessing (CSV)",
                processed.to_csv(index=False).encode("utf-8"),
                file_name="processed_dataset.csv", mime="text/csv",
                icon=":material/download:",
            )

    st.write("")
    n1, n2 = st.columns(2)
    n1.page_link("views/supervised.py", label="Lanjut ke Supervised Learning",
                 icon=":material/arrow_forward:")
    n2.page_link("views/clustering.py", label="Lanjut ke Unsupervised Learning",
                 icon=":material/arrow_forward:")
