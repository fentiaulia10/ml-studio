"""Fungsi preprocessing yang dapat dipilih pengguna di halaman Upload Data"""
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

MISSING_METHODS = ["Tidak Ada Perubahan", "Hapus Baris", "Mean", "Median", "Modus"]
ENCODING_METHODS = ["Tidak Ada Perubahan", "Label Encoding", "One-Hot Encoding"]
SCALING_METHODS = ["Tidak Ada Scaling", "StandardScaler", "MinMaxScaler"]


# ==========================================
# 1. MISSING VALUE HANDLING
# ==========================================

def handle_missing_values(df: pd.DataFrame, method: str) -> pd.DataFrame:
    data = df.copy()

    if method == "Hapus Baris":
        data = data.dropna().reset_index(drop=True)

    elif method in ("Mean", "Median"):
        numeric_columns = data.select_dtypes(include="number").columns
        for column in numeric_columns:
            if data[column].isnull().any():
                fill = data[column].mean() if method == "Mean" else data[column].median()
                data[column] = data[column].fillna(fill)

    elif method == "Modus":
        for column in data.columns:
            if data[column].isnull().any():
                mode_values = data[column].mode()
                if not mode_values.empty:
                    data[column] = data[column].fillna(mode_values.iloc[0])

    return data


# ==========================================
# 2. DUPLICATE DATA HANDLING
# ==========================================

def handle_duplicates(df: pd.DataFrame, remove: bool = False) -> tuple[pd.DataFrame, int]:
    data = df.copy()
    duplicate_count = int(data.duplicated().sum())
    if remove:
        data = data.drop_duplicates().reset_index(drop=True)
    return data, duplicate_count


# ==========================================
# 3. CATEGORICAL DATA ENCODING
# ==========================================

def encode_categorical(df: pd.DataFrame, method: str, columns=None) -> pd.DataFrame:
    data = df.copy()

    if not columns or method == "Tidak Ada Perubahan":
        return data

    if method == "Label Encoding":
        for column in columns:
            if column in data.columns:
                values = data[column].astype("string").fillna("Missing")
                codes, _ = pd.factorize(values)
                data[column] = codes

    elif method == "One-Hot Encoding":
        valid_columns = [c for c in columns if c in data.columns]
        data = pd.get_dummies(data, columns=valid_columns, dtype=int)

    return data


# ==========================================
# 4. FEATURE SCALING
# ==========================================

def scale_features(df: pd.DataFrame, method: str, columns=None) -> pd.DataFrame:
    data = df.copy()

    if not columns or method == "Tidak Ada Scaling":
        return data

    if method == "StandardScaler":
        scaler = StandardScaler()
    elif method == "MinMaxScaler":
        scaler = MinMaxScaler()
    else:
        return data

    valid_columns = [c for c in columns if c in data.columns]
    if valid_columns:
        data[valid_columns] = scaler.fit_transform(data[valid_columns])

    return data
