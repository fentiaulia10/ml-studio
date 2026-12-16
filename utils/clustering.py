"""Model Unsupervised Learning"""
from __future__ import annotations

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ALGORITHMS = ["Fuzzy C-Means (FCM)", "Gaussian Mixture Model (GMM)"]


def check_features(X: pd.DataFrame) -> str | None:
    """Pemeriksaan data sebelum clustering. Mengembalikan pesan error atau None."""
    if X.isnull().all().any():
        return "Ada variabel yang seluruh datanya kosong."
    if not np.isfinite(X.fillna(0).to_numpy(dtype=float)).all():
        return "Data mengandung nilai tak hingga."
    if (X.nunique(dropna=True) <= 1).any():
        return "Ada variabel konstan. Pilih variabel lain."
    return None


def prepare_data(X: pd.DataFrame) -> np.ndarray:
    """Isi missing values dengan median, lalu standardisasi (wajib untuk metode berbasis jarak)."""
    X = X.fillna(X.median())
    return StandardScaler().fit_transform(X)


def run_fcm(X_scaled: np.ndarray, n_clusters: int, m: float = 2.0,
            error: float = 0.005, maxiter: int = 1000, seed: int = 42):
    """Fuzzy C-Means. skfuzzy menerima data berbentuk (fitur x sampel), jadi di-transpose."""
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        data=X_scaled.T, c=n_clusters, m=m, error=error, maxiter=int(maxiter), seed=seed,
    )
    labels = np.argmax(u, axis=0) + 1
    # Partition Entropy: makin kecil makin baik (keanggotaan makin tegas)
    pe = -np.sum(u * np.log(u + 1e-10)) / X_scaled.shape[0]
    membership = pd.DataFrame(u.T, columns=[f"Membership_{i + 1}" for i in range(n_clusters)])
    extra_metrics = {"FPC": float(fpc), "Partition Entropy": float(pe)}
    return labels, membership, extra_metrics


def run_gmm(X_scaled: np.ndarray, n_clusters: int, covariance_type: str = "full",
            n_init: int = 10, seed: int = 42):
    model = GaussianMixture(
        n_components=n_clusters, covariance_type=covariance_type,
        random_state=seed, n_init=int(n_init), reg_covar=1e-6,
    ).fit(X_scaled)
    labels = model.predict(X_scaled) + 1
    probs = pd.DataFrame(model.predict_proba(X_scaled),
                         columns=[f"Probability_{i + 1}" for i in range(n_clusters)])
    extra_metrics = {"AIC": float(model.aic(X_scaled)), "BIC": float(model.bic(X_scaled))}
    return labels, probs, extra_metrics


def evaluation_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """Metrik internal yang berlaku untuk semua algoritma."""
    if len(np.unique(labels)) < 2:
        return {}
    return {
        "Silhouette": float(silhouette_score(X_scaled, labels)),
        "Davies-Bouldin": float(davies_bouldin_score(X_scaled, labels)),
        "Calinski-Harabasz": float(calinski_harabasz_score(X_scaled, labels)),
    }


def scan_k(X_scaled: np.ndarray, algorithm: str, k_range=range(2, 9), **params) -> pd.DataFrame:
    """Hitung metrik untuk beberapa jumlah cluster, sebagai bantuan memilih k."""
    rows = []
    for k in k_range:
        if algorithm.startswith("Fuzzy"):
            labels, _, extra = run_fcm(X_scaled, k, **params)
            rows.append({"k": k, "FPC": extra["FPC"],
                         "Silhouette": silhouette_score(X_scaled, labels)})
        else:
            labels, _, extra = run_gmm(X_scaled, k, **params)
            rows.append({"k": k, "BIC": extra["BIC"],
                         "Silhouette": silhouette_score(X_scaled, labels)})
    return pd.DataFrame(rows)


def diagnose(X_scaled: np.ndarray, labels: np.ndarray, metrics: dict) -> str | None:
    """Deteksi hasil clustering yang tidak wajar (mis. Silhouette = 1, Davies-Bouldin = 0).

    Biasanya terjadi bila variabel yang dipilih hanya punya sedikit kombinasi nilai unik
    (variabel diskrit/kategori hasil encoding, atau banyak baris identik), sehingga tiap
    cluster berisi titik-titik yang persis sama.
    """
    n_unique = len(np.unique(np.round(X_scaled, 6), axis=0))
    k = len(np.unique(labels))
    if n_unique <= 3 * k:
        return (f"Data yang di-cluster hanya memiliki {n_unique} kombinasi nilai unik dari "
                f"{len(X_scaled)} baris, sehingga tiap cluster berisi titik yang identik. "
                "Metrik evaluasi menjadi tidak bermakna. Pilih variabel numerik kontinu "
                "(bukan hasil encoding atau variabel kategori).")
    if metrics.get("Silhouette", 0) > 0.98 or metrics.get("Davies-Bouldin", 1) < 0.01:
        return ("Nilai Silhouette mendekati 1 / Davies-Bouldin mendekati 0 terlalu sempurna "
                "untuk data nyata. Periksa kembali variabel yang dipilih dan hasil preprocessing.")
    return None
