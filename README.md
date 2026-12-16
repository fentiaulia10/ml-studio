# ML Studio

Aplikasi web untuk analisis **Supervised Learning** (regresi) dan **Unsupervised Learning** (clustering) tanpa menulis kode. Pengguna cukup mengunggah dataset CSV, melakukan preprocessing, memilih variabel dan algoritma, mengatur parameter, lalu melihat hasil analisis secara interaktif.

🔗 **Aplikasi online:** `https://<nama-app>.streamlit.app` *(ganti setelah deploy)*

## Fitur

| Halaman | Isi |
|---|---|
| **Home** | Deskripsi aplikasi, anggota kelompok, navigasi ke modul |
| **Upload Data** | Upload CSV (separator otomatis), validasi batasan, preview, tipe data, statistik deskriptif, missing values, dataset contoh. **Preprocessing**: penanganan missing values (hapus baris, mean, median, modus), hapus duplikat, encoding (label / one-hot), scaling (Standard / MinMax), download dataset hasil preprocessing |
| **Supervised Learning** | Pilih target & prediktor, pilih algoritma, atur parameter dan proporsi train/test. Hasil: perbandingan MAE, RMSE, R², model terbaik (RMSE terkecil), grafik aktual vs prediksi, feature importance, tabel prediksi, download CSV |
| **Unsupervised Learning** | Pilih variabel, algoritma, jumlah cluster, dan parameter. Bantuan memilih jumlah cluster (FPC/BIC + silhouette). Hasil: metrik evaluasi, visualisasi PCA, jumlah anggota cluster, profil cluster, tabel keanggotaan, download CSV |
| **Results** | Ringkasan hasil supervised & unsupervised, riwayat eksperimen untuk membandingkan model, download CSV |

### Algoritma
- **Supervised (regresi):** Random Forest Regression, AdaBoost Regression (weak learner: Decision Tree)
- **Unsupervised (clustering):** Fuzzy C-Means (FCM) dan Gaussian Mixture Model (GMM), keduanya dari materi Advanced Clustering

### Metrik evaluasi
- **Regresi:** MAE, RMSE, R²
- **Clustering:** Silhouette, Davies-Bouldin, Calinski-Harabasz, ditambah FPC & Partition Entropy (FCM) atau AIC & BIC (GMM)

### Catatan metodologi
- Pada supervised learning, penanganan missing values dan encoding cadangan berada di dalam `Pipeline` sehingga hanya di-fit pada data training (mencegah data leakage). Random Forest dan AdaBoost tidak memerlukan scaling.
- Pada unsupervised learning, variabel selalu distandardisasi (StandardScaler) karena FCM dan GMM sensitif terhadap skala.

## Dataset

Dataset utama: **Concrete Compressive Strength** (UCI Machine Learning Repository), `data/Concrete_Data.csv`. Berisi 1.030 observasi dan 9 variabel numerik: 8 komposisi campuran beton dan umur beton sebagai prediktor, serta kuat tekan beton (MPa) sebagai target.

## Batasan
- Format CSV, maksimal 5 MB, 5.000 baris, 30 variabel
- Semua algoritma berjalan di CPU

## Struktur folder

```
ml-studio/
├── app.py                  # titik masuk, navigasi, kunci session_state
├── views/                  # satu file = satu halaman
│   ├── home.py
│   ├── upload.py
│   ├── supervised.py
│   ├── clustering.py
│   └── results.py
├── utils/
│   ├── data.py             # baca & validasi CSV
│   ├── preprocessing.py    # missing values, duplikat, encoding, scaling
│   ├── supervised.py       # Random Forest & AdaBoost
│   ├── clustering.py       # Fuzzy C-Means & GMM, metrik evaluasi
│   └── ui.py               # komponen tampilan bersama
├── data/                   # dataset contoh
├── assets/logo.svg
├── .streamlit/config.toml  # tema & batas upload 5 MB
└── requirements.txt
```

## Menjalankan secara lokal (Python 3.13)

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
py -3.13 -m venv .venv            # Mac: python3.13 -m venv .venv
.venv\Scripts\activate            # Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Petunjuk penggunaan
1. Buka **Upload Data**, unggah CSV atau pilih dataset contoh *Concrete Compressive Strength*.
2. (Opsional) Atur preprocessing lalu klik **Terapkan preprocessing**. Dataset hasil preprocessing otomatis dipakai di halaman analisis.
3. Buka **Supervised Learning**, pilih target, prediktor, algoritma, parameter, dan proporsi testing, lalu klik **Jalankan analisis**.
4. Buka **Unsupervised Learning**, pilih variabel, algoritma, dan jumlah cluster, lalu klik **Jalankan clustering**. Gunakan *Bantu menentukan jumlah cluster* bila perlu.
5. Buka **Results** untuk melihat ringkasan, membandingkan eksperimen, dan mengunduh hasil.

## Anggota & pembagian tugas

| Nama | NIM | Tugas |
|---|---|---|
| Erlinda Anggi Nadia | 24031030008 | Upload Data & preprocessing (`views/upload.py`, `utils/data.py`, `utils/preprocessing.py`) |
| Fenti Auliasari | 24031030019 | Integrasi, Home, Tampilan, Deployment, README |
| Venusee Divaluna Rehanawisti | 24031030025 | Results, testing, dataset (`views/results.py`, `data/`) |
| Chealsea Mumtama Azzahra | 24031030033 | Supervised Learning (`views/supervised.py`, `utils/supervised.py`) |
| Nasywa Nazala Maysan | 24031030047 | Unsupervised Learning (`views/clustering.py`, `utils/clustering.py`) |

