"""Membaca dan memvalidasi dataset CSV."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

# Batasan sesuai ketentuan tugas
MAX_FILE_MB = 5
MAX_ROWS = 5000
MAX_COLS = 30

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Dataset contoh bawaan aplikasi (ada di folder data/)
SAMPLE_DATASETS = {
    "Concrete Compressive Strength": "Concrete_Data.csv",
}


def _read_csv(raw: bytes, sep: str | None = None) -> pd.DataFrame:
    """Baca CSV dari bytes; separator dideteksi otomatis bila sep=None."""
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, engine="python", encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Encoding file tidak dikenali. Simpan ulang file sebagai CSV UTF-8.")
    # Menghapus spasi di awal/akhir nama kolom (contoh: kolom target Concrete)
    df.columns = df.columns.str.strip()
    return df


def load_and_validate_csv(source, sep: str | None = None) -> tuple[pd.DataFrame | None, str | None]:
    """Membaca file CSV (Uploaded File Streamlit atau bytes) lalu memvalidasi batasan.
    Mengembalikan (df, None) jika valid, atau (None, pesan_error) jika tidak valid.
    """
    raw = source if isinstance(source, bytes) else source.getvalue()

    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        return None, f"Ukuran file {len(raw) / 1024 / 1024:.1f} MB melebihi batas {MAX_FILE_MB} MB."

    try:
        df = _read_csv(raw, sep)
    except Exception as e:  # noqa: BLE001
        return None, f"Gagal membaca file CSV: {e}"

    if df.empty:
        return None, "Dataset kosong."
    if df.shape[1] < 2:
        return None, "Dataset minimal harus memiliki 2 kolom. Cek kembali separator CSV."
    if len(df) > MAX_ROWS:
        return None, f"Jumlah observasi {len(df):,} melebihi batas {MAX_ROWS:,} baris.".replace(",", ".")
    if df.shape[1] > MAX_COLS:
        return None, f"Jumlah variabel {df.shape[1]} melebihi batas {MAX_COLS} kolom."
    return df, None


def load_sample(fname: str) -> pd.DataFrame:
    """Baca salah satu dataset contoh di folder data/."""
    df, err = load_and_validate_csv((DATA_DIR / fname).read_bytes(), ",")
    if err:
        raise ValueError(err)
    return df


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per kolom: tipe data, missing, persentase missing, jumlah nilai unik."""
    return pd.DataFrame({
        "Variabel": df.columns,
        "Tipe data": df.dtypes.astype(str).values,
        "Missing": df.isnull().sum().values,
        "Missing (%)": (df.isnull().mean().values * 100).round(2),
        "Nilai unik": df.nunique().values,
    })
