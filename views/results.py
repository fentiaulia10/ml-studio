"""Halaman Results"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.ui import card, card_title, metric_row, page_header

page_header(
    "Results",
    "Langkah 4 · Ringkasan hasil Supervised Learning dan Unsupervised Learning.",
)

sup = st.session_state.supervised_results
uns = st.session_state.unsupervised_results
hist = st.session_state.history

if sup is None and uns is None:
    st.info("Belum ada analisis yang dijalankan.")
    c1, c2 = st.columns(2)
    c1.page_link("views/supervised.py", label="Jalankan Supervised Learning", icon=":material/target:")
    c2.page_link("views/clustering.py", label="Jalankan Unsupervised Learning", icon=":material/bubble_chart:")
    st.stop()

tab_sup, tab_uns, tab_hist = st.tabs(
    ["Supervised Learning", "Unsupervised Learning", "Riwayat eksperimen"])

# ======================= SUPERVISED =======================
with tab_sup:
    if sup is None:
        st.info("Belum ada hasil Supervised Learning. Silakan jalankan analisis terlebih dahulu.")
    else:
        best = sup["best_model"]
        comparison = sup["comparison"]
        metric_row({
            "Model terbaik": best,
            "MAE": float(comparison.loc["MAE", best]),
            "RMSE": float(comparison.loc["RMSE", best]),
            "R²": float(comparison.loc["R2", best]),
        })
        left, right = st.columns([1, 1.3], gap="medium")
        with left, card("sup_cmp"):
            card_title("Perbandingan performa model",
                       f"Dataset {sup['dataset']} · target {sup['target']}")
            st.dataframe(comparison.round(4), width="stretch")
            st.success(f"Model terbaik berdasarkan RMSE adalah **{best}**.")
            c1, c2 = st.columns(2)
            c1.metric("Data training", sup["train_size"], border=True)
            c2.metric("Data testing", sup["test_size"], border=True)
        with right, card("sup_chart"):
            card_title("Visualisasi evaluasi model", "Error (MAE, RMSE) dan R² tiap model")
            long = comparison.reset_index(names="Metrik").melt(
                id_vars="Metrik", var_name="Model", value_name="Nilai")
            fig = px.bar(long, x="Metrik", y="Nilai", color="Model", barmode="group",
                         text_auto=".2f")
            fig.update_layout(height=360, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch", theme=None)

        with card("sup_pred"):
            card_title("Hasil prediksi pada data testing")
            models = sup["models"]
            first = sup[models[0]]["predictions"]
            prediction_result = pd.DataFrame({"Actual": first["Actual"]}, index=first.index)
            for key in models:
                prediction_result[f"Prediction {sup[key]['name']}"] = sup[key]["predictions"]["Predicted"]
            st.dataframe(prediction_result.round(4), width="stretch", height=300)
            st.download_button(
                "Download hasil prediksi (CSV)",
                prediction_result.to_csv(index_label="index_asli").encode("utf-8"),
                file_name="hasil_prediksi.csv", mime="text/csv",
                icon=":material/download:", type="primary", key="download_supervised",
            )

# ======================= UNSUPERVISED =======================
with tab_uns:
    if uns is None:
        st.info("Belum ada hasil Unsupervised Learning. "
                "Silakan jalankan analisis clustering terlebih dahulu.")
    else:
        metric_row({"Jumlah cluster": uns["n_clusters"], **uns["metrics"]})
        if uns.get("warning"):
            st.warning(uns["warning"], icon=":material/warning:")
        hasil = uns["hasil"]
        cluster_str = np.char.add("Cluster ", uns["labels"].astype(str))

        left, right = st.columns([1.6, 1], gap="medium")
        with left, card("uns_pca"):
            card_title("Visualisasi cluster dengan PCA",
                       f"{uns['algorithm']} · dataset {uns['dataset']}")
            plot_df = pd.DataFrame({"PC1": uns["X_pca"][:, 0], "PC2": uns["X_pca"][:, 1],
                                    "Cluster": cluster_str})
            fig = px.scatter(plot_df, x="PC1", y="PC2", color="Cluster", opacity=0.7, render_mode="svg",
                             category_orders={"Cluster": sorted(set(cluster_str))})
            fig.update_layout(height=400, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch", theme=None)
            st.caption(f"Total variansi PCA: {uns['pca_variance'].sum():.2%}")
        with right, card("uns_size"):
            card_title("Jumlah anggota cluster", "Proporsi anggota tiap cluster")
            jumlah = (pd.Series(cluster_str).value_counts().sort_index()
                      .rename_axis("Cluster").reset_index(name="Jumlah Anggota"))
            fig = px.pie(jumlah, names="Cluster", values="Jumlah Anggota", hole=0.65)
            fig.update_traces(textinfo="value+percent")
            fig.update_layout(height=400, margin=dict(t=20),
                              legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
            st.plotly_chart(fig, width="stretch", theme=None)

        with card("uns_tab"):
            card_title("Profil setiap cluster", "Rata-rata variabel per cluster")
            st.dataframe(hasil.groupby("Cluster")[uns["selected_features"]].mean().round(2),
                         width="stretch")
            card_title("Tabel hasil clustering")
            st.dataframe(hasil, width="stretch", height=300)
            st.download_button(
                "Download hasil clustering (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                file_name="hasil_clustering.csv", mime="text/csv",
                icon=":material/download:", type="primary", key="download_unsupervised",
            )

# ======================= RIWAYAT =======================
with tab_hist:
    if not hist:
        st.info("Belum ada riwayat.")
    else:
        hist_df = pd.DataFrame(hist)
        for i, (modul, part) in enumerate(hist_df.groupby("Modul", sort=False)):
            with card(f"hist{i}"):
                card_title(modul, "Setiap analisis yang dijalankan tercatat di sini untuk dibandingkan")
                st.dataframe(part.dropna(axis=1, how="all"), width="stretch", hide_index=True)
        st.download_button(
            "Download riwayat (CSV)", hist_df.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_eksperimen.csv", mime="text/csv", icon=":material/download:",
        )
        if st.button("Hapus riwayat"):
            st.session_state.history = []
            st.rerun()
