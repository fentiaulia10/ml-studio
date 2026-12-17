"""Halaman Unsupervised Learning"""
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from utils.clustering import (
    ALGORITHMS, check_features, diagnose, evaluation_metrics, prepare_data, run_fcm, run_gmm, scan_k,
)
from utils.ui import card, card_title, metric_row, page_header

page_header(
    "Unsupervised Learning",
    "Langkah 3 · Clustering dengan Fuzzy C-Means (FCM) dan Gaussian Mixture Model (GMM).",
)

data = st.session_state.df
if data is None:
    st.warning("Dataset belum tersedia. Silakan unggah dataset terlebih dahulu.")
    st.page_link("views/upload.py", label="Ke halaman Upload Data", icon=":material/upload_file:")
    st.stop()

numeric_features = data.select_dtypes(include="number").columns.tolist()
if len(numeric_features) < 2:
    st.warning("Dataset tidak memiliki minimal 2 variabel numerik untuk clustering.")
    st.stop()

if st.session_state.processed_data is not None:
    st.caption(":material/check_circle: Memakai dataset **hasil preprocessing**.")

# Kartu metrik hasil terakhir, selebar halaman
res = st.session_state.unsupervised_results
if res is not None and res["dataset"] == st.session_state.df_name:
    metric_row({"Jumlah cluster": res["n_clusters"], **res["metrics"]})

left, right = st.columns([1, 2.6], gap="medium")

# ======================= PENGATURAN =======================
with left, card("pengaturan"):
    card_title("Pengaturan clustering", "Pilih variabel, algoritma, dan parameter")

    selected_features = st.multiselect("Variabel numerik", numeric_features,
                                       default=numeric_features)
    algorithm = st.selectbox("Algoritma clustering", ALGORITHMS)
    n_clusters = st.slider("Jumlah cluster", 2, 10, 3)

    params = {}
    if algorithm.startswith("Fuzzy"):
        params["m"] = st.number_input("Fuzziness (m)", 1.1, 5.0, 2.0, step=0.1,
                                      help="Makin besar, keanggotaan makin 'kabur' (fuzzy).")
        params["error"] = st.number_input("Error tolerance", 0.0001, 0.1, 0.005, format="%.4f")
        params["maxiter"] = st.number_input("Maksimum iterasi", 100, 5000, 1000, step=100)
    else:
        params["covariance_type"] = st.selectbox("Covariance type",
                                                 ["full", "tied", "diag", "spherical"])
        params["n_init"] = st.number_input("Jumlah inisialisasi", 1, 20, 10)

    st.caption("Data otomatis distandardisasi (StandardScaler) dan missing values "
               "diisi median sebelum clustering.")
    run = st.button("Jalankan clustering", type="primary", width="stretch")

with right:
    if len(selected_features) < 2:
        st.error("Pilih minimal 2 variabel numerik.")
        st.stop()

    X = data[selected_features].copy()
    problem = check_features(X)
    if problem:
        st.error(problem)
        st.stop()
    X_scaled = prepare_data(X)

    # ======================= BANTUAN MEMILIH JUMLAH CLUSTER =======================
    with st.expander("Bantu menentukan jumlah cluster", icon=":material/lightbulb:"):
        if st.button("Hitung untuk k = 2 sampai 8"):
            with st.spinner("Menghitung..."):
                tbl = scan_k(X_scaled, algorithm, **params)
            first = tbl.columns[1]
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.line(tbl, x="k", y=first, markers=True,
                                    title="FPC (makin besar makin baik)" if first == "FPC"
                                    else "BIC (makin kecil makin baik)"),
                            width="stretch", theme=None)
            c2.plotly_chart(px.line(tbl, x="k", y="Silhouette", markers=True,
                                    title="Silhouette (makin besar makin baik)"),
                            width="stretch", theme=None)

    # ======================= MENJALANKAN CLUSTERING =======================
    if run:
        if len(X_scaled) <= n_clusters:
            st.error("Jumlah observasi harus lebih besar dari jumlah cluster.")
            st.stop()
        with st.spinner("Menjalankan clustering..."):
            if algorithm.startswith("Fuzzy"):
                labels, extra_cols, extra_metrics = run_fcm(X_scaled, n_clusters, **params)
            else:
                labels, extra_cols, extra_metrics = run_gmm(X_scaled, n_clusters, **params)

            hasil = data.copy()
            hasil["Cluster"] = labels
            for col in extra_cols.columns:
                hasil[col] = extra_cols[col].round(4).values

            metrics = {**evaluation_metrics(X_scaled, labels), **extra_metrics}
            warning = diagnose(X_scaled, labels, metrics)
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)

        st.session_state.unsupervised_results = {
            "dataset": st.session_state.df_name,
            "algorithm": algorithm,
            "n_clusters": n_clusters,
            "params": params,
            "metrics": metrics,
            "selected_features": selected_features,
            "hasil": hasil,
            "labels": labels,
            "X_pca": X_pca,
            "pca_variance": pca.explained_variance_ratio_,
            "warning": warning,
        }
        st.session_state.history.append({
            "Waktu": datetime.now().strftime("%H:%M:%S"),
            "Modul": "Unsupervised Learning",
            "Dataset": st.session_state.df_name,
            "Algoritma": algorithm,
            "Parameter": str({"n_clusters": n_clusters, **params}),
            **{k: round(v, 4) for k, v in metrics.items()},
        })
        st.rerun()

    # ======================= HASIL =======================
    if res is None or res["dataset"] != st.session_state.df_name:
        with card("kosong"):
            card_title("Hasil clustering")
            st.info("Atur clustering pada kartu **Pengaturan clustering**, lalu klik "
                    "**Jalankan clustering**.", icon=":material/tune:")
        st.stop()

    if res.get("warning"):
        st.warning(res["warning"], icon=":material/warning:")
    
    hasil, labels = res["hasil"], res["labels"]
    cluster_str = np.char.add("Cluster ", labels.astype(str))

    with card("hasil"):
        card_title(res["algorithm"],
                   f"{res['n_clusters']} cluster · {len(res['selected_features'])} variabel · "
                   f"parameter: {res['params']}")
        t_pca, t_size, t_prof, t_tab = st.tabs(
            ["Visualisasi PCA", "Jumlah anggota", "Profil cluster", "Tabel hasil"])

        with t_pca:
            ev = res["pca_variance"] * 100
            plot_df = pd.DataFrame({"PC1": res["X_pca"][:, 0], "PC2": res["X_pca"][:, 1],
                                    "Cluster": cluster_str})
            fig = px.scatter(plot_df, x="PC1", y="PC2", color="Cluster", opacity=0.7, render_mode="svg",
                             category_orders={"Cluster": sorted(set(cluster_str))},
                             labels={"PC1": f"PC1 ({ev[0]:.1f}% varians)",
                                     "PC2": f"PC2 ({ev[1]:.1f}% varians)"},
                             title=f"Visualisasi clustering {res['algorithm']}")
            st.plotly_chart(fig, width="stretch", theme=None)
            st.caption(f"Total variansi yang dijelaskan 2 komponen PCA: {ev.sum():.2f}%")

        with t_size:
            jumlah = (pd.Series(cluster_str).value_counts().sort_index()
                      .rename_axis("Cluster").reset_index(name="Jumlah Anggota"))
            c1, c2 = st.columns([1.3, 1])
            fig = px.pie(jumlah, names="Cluster", values="Jumlah Anggota", hole=0.65,
                         title="Proporsi anggota tiap cluster")
            fig.update_traces(textinfo="value+percent")
            fig.add_annotation(text=f"<b>{len(hasil):,}</b><br>data".replace(",", "."),
                               showarrow=False, font_size=18)
            fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
            c1.plotly_chart(fig, width="stretch", theme=None)
            c2.dataframe(jumlah, width="stretch", hide_index=True)

        with t_prof:
            feats = res["selected_features"]
            profil = hasil.groupby("Cluster")[feats].mean().round(2)
            st.dataframe(profil, width="stretch")
            z = (profil - hasil[feats].mean()) / hasil[feats].std()
            fig = px.imshow(z, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-2, zmax=2,
                            aspect="auto", labels={"color": "z-score"},
                            title="Rata-rata variabel per cluster (z-score)")
            fig.update_yaxes(tickprefix="Cluster ", type="category")
            st.plotly_chart(fig, width="stretch", theme=None)
            st.caption("Merah = di atas rata-rata keseluruhan, biru = di bawah rata-rata.")

        with t_tab:
            st.dataframe(hasil, width="stretch", height=320)
            st.download_button(
                "Download hasil clustering (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                file_name="hasil_clustering.csv", mime="text/csv",
                icon=":material/download:", type="primary",
            )

    with st.expander("Cara membaca metrik"):
        st.markdown(
            "- **Silhouette** (−1 sampai 1): makin besar makin baik.\n"
            "- **Davies-Bouldin** (≥ 0): makin kecil makin baik.\n"
            "- **Calinski-Harabasz**: makin besar makin baik.\n"
            "- **FPC** (Fuzzy Partition Coefficient, 1/c sampai 1): makin mendekati 1, "
            "pembagian cluster makin tegas.\n"
            "- **Partition Entropy**: makin kecil makin baik.\n"
            "- **AIC / BIC** (GMM): makin kecil makin baik; berguna untuk membandingkan jumlah cluster."
        )
