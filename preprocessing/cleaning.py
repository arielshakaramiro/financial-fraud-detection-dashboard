# © 2025 Ariel Shakaramiro - All rights reserved.
# Unauthorized copying or commercial use of this file is strictly prohibited.
"""
preprocessing/cleaning.py

Fungsi-fungsi pembersihan data:
- Penghapusan baris kembar
- Penanganan nilai kosong (missing values)

Catatan penting:
Di sini sengaja TIDAK ada pembuangan outlier. Versi sebelumnya membuang transaksi
normal yang nilainya tidak biasa (IQR) dan mempertahankan semua fraud, dan itu
berjalan sebelum data dibagi. Akibatnya data uji hanya berisi fraud dan transaksi
normal yang paling biasa, sehingga skornya jauh lebih tinggi dari kenyataan.
Transaksi normal yang tidak biasa justru kasus yang harus bisa dibedakan model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Isi nilai kosong.
    - Kolom numerik  -> median atau mean (sesuai `strategy`)
    - Kolom kategorikal -> modus (nilai paling sering muncul)

    Tidak mengubah df asli (return copy baru).
    """
    if strategy not in ("median", "mean"):
        raise ValueError("strategy harus 'median' atau 'mean'")

    df = df.copy()
    numeric_cols = df.select_dtypes(include=np.number).columns
    categorical_cols = df.select_dtypes(exclude=np.number).columns

    for col in numeric_cols:
        if df[col].isna().any():
            fill_value = df[col].median() if strategy == "median" else df[col].mean()
            df[col] = df[col].fillna(fill_value)

    for col in categorical_cols:
        if df[col].isna().any():
            mode = df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            df[col] = df[col].fillna(fill_value)

    return df


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Buang baris yang seluruh kolomnya sama persis, sisakan satu.

    Kalau dibiarkan, transaksi yang sama bisa masuk ke data latih dan data uji
    sekaligus, sehingga model diuji dengan jawaban yang sudah pernah dilihatnya.
    """
    return df.drop_duplicates().reset_index(drop=True)
