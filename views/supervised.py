"""Halaman Supervised Learning"""
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.supervised import MODEL_NAMES, run_supervised_learning
from utils.ui import card, card_title, metric_row, page_header

page_header(
    "Supervised Learning",
    "Langkah 2 · Prediksi nilai target (regresi) dengan Random Forest dan AdaBoost.",
)

data = st.session_state.df
if data is None:
    st.warning("Dataset belum tersedia. Silakan unggah dataset terlebih dahulu.")
    st.page_link("views/upload.py", label="Ke halaman Upload Data", icon=":material/upload_file:")
    st.stop()

if st.session_state.processed_data is not None:
    st.caption(":material/check_circle: Memakai dataset **hasil preprocessing**.")

# Kartu metrik model terbaik, selebar halaman
results = st.session_state.supervised_results
if results is not None and results["dataset"] == st.session_state.df_name:
    best = results["best_model"]
    m = results["comparison"][best]
    metric_row({
        "Model terbaik": best,
        "MAE": float(m["MAE"]),
        "RMSE": float(m["RMSE"]),
        "R²": float(m["R2"]),
        "Data training": results["train_size"],
        "Data testing": results["test_size"],
    })

left, right = st.columns([1, 2.6], gap="medium")

# ======================= PENGATURAN =======================
with left, card("pengaturan"):
    card_title("Pengaturan model", "Pilih variabel, algoritma, dan parameter")

    numeric_cols = data.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.error("Regresi membutuhkan variabel target numerik, tetapi dataset tidak memilikinya.")
        st.stop()
    # Default: kolom target Concrete bila ada, selain itu kolom numerik terakhir
    target_default = "Concrete compressive strength(MPa, megapascals)"
    default_index = (numeric_cols.index(target_default) if target_default in numeric_cols
                     else len(numeric_cols) - 1)
    target = st.selectbox("Variabel target (Y)", numeric_cols, index=default_index,
                          help="Regresi: target harus numerik.")

    predictor_options = [c for c in data.columns if c != target]
    selected_features = st.multiselect("Variabel prediktor (X)", predictor_options,
                                       default=predictor_options)

    algo_labels = st.multiselect("Algoritma", list(MODEL_NAMES.values()),
                                 default=list(MODEL_NAMES.values()),
                                 help="Pilih satu atau keduanya untuk dibandingkan.")
    selected_models = [k for k, v in MODEL_NAMES.items() if v in algo_labels]

    test_pct = st.slider("Proporsi data testing (%)", 10, 50, 20, step=5)
    st.caption(f"Training {100 - test_pct}% · Testing {test_pct}%")

    rf_params, ada_params = {}, {}
    if "random_forest" in selected_models:
        with st.expander("Parameter Random Forest", expanded=True):
            rf_params["n_estimators"] = st.number_input("Jumlah pohon (n_estimators)",
                                                        10, 1000, 200, step=10)
            depth = st.selectbox("Maksimum kedalaman pohon", ["None", 5, 10, 20, 30])
            rf_params["max_depth"] = None if depth == "None" else int(depth)
            rf_params["min_samples_split"] = st.number_input("Minimum sampel untuk split", 2, 20, 2)
    if "adaboost" in selected_models:
        with st.expander("Parameter AdaBoost", expanded=True):
            ada_params["n_estimators"] = st.number_input("Jumlah estimator", 10, 1000, 100, step=10)
            ada_params["learning_rate"] = st.number_input("Learning rate", 0.01, 2.0, 0.1, step=0.05)
            ada_params["max_depth"] = st.number_input("Kedalaman weak learner", 1, 20, 3)

    run = st.button("Jalankan analisis", type="primary", width="stretch")

# ======================= TRAINING =======================
with right:
    if run:
        info = st.session_state.get("preprocessing_info") or {}
        if not selected_features:
            st.error("Pilih minimal satu variabel prediktor.")
            st.stop()
        if not selected_models:
            st.error("Pilih minimal satu algoritma.")
            st.stop()
        try:
            with st.spinner("Sedang melatih model..."):
                results = run_supervised_learning(
                    df=data, target=target, features=selected_features,
                    test_size=test_pct / 100, random_state=42,
                    rf_params={k: int(v) if isinstance(v, float) else v for k, v in rf_params.items()},
                    ada_params={"n_estimators": int(ada_params.get("n_estimators", 100)),
                                "learning_rate": float(ada_params.get("learning_rate", 0.1)),
                                "max_depth": int(ada_params.get("max_depth", 3))},
                    models=selected_models,
                )
        except Exception as e:  # noqa: BLE001
            st.error(f"Terjadi kesalahan saat analisis: {e}")
            st.stop()

        results["dataset"] = st.session_state.df_name
        results["target_scaled"] = target in info.get("scaled_columns", [])
        st.session_state.supervised_results = results
        for key in selected_models:
            r = results[key]
            st.session_state.history.append({
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Modul": "Supervised (Regresi)",
                "Dataset": st.session_state.df_name,
                "Algoritma": r["name"],
                "Parameter": str(r["params"]),
                **{k: round(float(v), 4) for k, v in r["metrics"].items()},
            })
        st.rerun()

    # ======================= HASIL =======================
    if results is None or results["dataset"] != st.session_state.df_name:
        with card("kosong"):
            card_title("Hasil analisis")
            st.info("Atur model pada kartu **Pengaturan model**, lalu klik **Jalankan analisis**.",
                    icon=":material/tune:")
        st.stop()

    if results.get("target_scaled"):
        st.warning("Variabel target ikut di-scaling saat preprocessing, sehingga nilai MAE/RMSE "
                   "berada dalam satuan hasil scaling, bukan satuan asli.")

    models = results["models"]
    comparison = results["comparison"]

    with card("hasil"):
        card_title(f"Hasil regresi · target: {results['target']}",
                   f"{len(results['features'])} prediktor · model terbaik berdasarkan RMSE: "
                   f"{results['best_model']}")
        t_cmp, t_pred, t_imp, t_tab = st.tabs(
            ["Perbandingan model", "Aktual vs prediksi", "Feature importance", "Hasil prediksi"])

        with t_cmp:
            st.dataframe(comparison.round(4), width="stretch")
            long = comparison.reset_index(names="Metrik").melt(
                id_vars="Metrik", var_name="Model", value_name="Nilai")
            c1, c2 = st.columns(2)
            fig = px.bar(long[long.Metrik.isin(["MAE", "RMSE"])], x="Metrik", y="Nilai",
                         color="Model", barmode="group", title="Perbandingan MAE dan RMSE",
                         text_auto=".2f")
            c1.plotly_chart(fig, width="stretch", theme=None)
            fig = px.bar(long[long.Metrik == "R2"], x="Model", y="Nilai", color="Model",
                         title="Perbandingan R²", text_auto=".3f")
            fig.update_layout(showlegend=False, yaxis_title="R²")
            c2.plotly_chart(fig, width="stretch", theme=None)

        with t_pred:
            cols = st.columns(len(models))
            for col, key in zip(cols, models):
                p = results[key]["predictions"]
                lo, hi = float(p.min().min()), float(p.max().max())
                fig = px.scatter(p, x="Actual", y="Predicted", opacity=0.65, render_mode="svg",
                                 title=f"{results[key]['name']} (R² = {results[key]['metrics']['R2']:.3f})")
                fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal",
                                         line=dict(dash="dash", color="#94A3B8")))
                fig.update_layout(xaxis_title="Aktual", yaxis_title="Prediksi", showlegend=False)
                col.plotly_chart(fig, width="stretch", theme=None)
            st.caption("Titik yang mendekati garis putus-putus berarti prediksi mendekati nilai aktual.")

        with t_imp:
            cols = st.columns(len(models))
            for col, key in zip(cols, models):
                imp = results[key]["feature_importance"].head(10).iloc[::-1]
                fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                             title=f"Feature importance {results[key]['name']}")
                fig.update_layout(yaxis_title=None, height=420)
                col.plotly_chart(fig, width="stretch", theme=None)

        with t_tab:
            first = results[models[0]]["predictions"]
            prediction_result = pd.DataFrame({"Actual": first["Actual"]}, index=first.index)
            for key in models:
                prediction_result[f"Prediction {results[key]['name']}"] = \
                    results[key]["predictions"]["Predicted"]
            st.dataframe(prediction_result.round(4), width="stretch", height=320)

            d1, d2, d3 = st.columns(3)
            d1.download_button("Download hasil prediksi",
                               prediction_result.to_csv(index_label="index_asli").encode("utf-8"),
                               file_name="hasil_prediksi.csv", mime="text/csv",
                               icon=":material/download:", type="primary", width="stretch")
            d2.download_button("Download evaluasi model",
                               comparison.to_csv().encode("utf-8"),
                               file_name="hasil_evaluasi_model.csv", mime="text/csv",
                               icon=":material/download:", width="stretch")
            imp_all = pd.concat([results[k]["feature_importance"].assign(Model=results[k]["name"])
                                 for k in models])
            d3.download_button("Download feature importance",
                               imp_all.to_csv(index=False).encode("utf-8"),
                               file_name="feature_importance.csv", mime="text/csv",
                               icon=":material/download:", width="stretch")

    with st.expander("Cara membaca hasil"):
        st.markdown(
            "- **MAE**: rata-rata selisih absolut antara prediksi dan nilai aktual (makin kecil makin baik).\n"
            "- **RMSE**: seperti MAE tetapi lebih menghukum kesalahan besar (makin kecil makin baik).\n"
            "- **R²**: proporsi variasi target yang dijelaskan model (1 = sempurna).\n"
            "- **Model terbaik** dipilih berdasarkan RMSE terkecil pada data testing.\n"
            "- **Feature importance**: seberapa besar kontribusi tiap variabel terhadap prediksi model."
        )
