"""Penyaringan tabel pelanggan dan pembuatan CSV ekspor. Tidak memakai Streamlit, supaya tabel di layar dan
berkas yang diunduh selalu berasal dari fungsi yang sama dan bisa diuji."""
from __future__ import annotations

import pandas as pd

KOLOM_PELANGGAN = ["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Segmen"]
_AWAL_RUMUS = ("=", "+", "-", "@", "\t", "\r")


def saring_segmen(df: pd.DataFrame, segmen: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Kosong = semua segmen."""
    return df if not segmen else df[df["Segmen"].isin(segmen)]


def cari_id(df: pd.DataFrame, cari: str) -> pd.DataFrame:
    """Cocok sebagian pada ID pelanggan (ketik sebagian digit atau seluruhnya)."""
    return df[df["CustomerID"].astype(str).str.contains(cari, regex=False)] if cari else df


def _aman_sel(nilai: object) -> object:
    """Nama segmen adalah teks bebas dari pengguna. Awalan rumus (=, +, -, @) diberi tanda petik agar tidak
    dijalankan sebagai rumus saat CSV dibuka di Excel/Sheets."""
    return "'" + nilai if isinstance(nilai, str) and nilai.startswith(_AWAL_RUMUS) else nilai


def _bulat_bila_utuh(s: pd.Series) -> pd.Series:
    return s.astype("int64") if (s.notna().all() and (s % 1 == 0).all()) else s


def csv_pelanggan(tabel: pd.DataFrame) -> bytes:
    """CSV dari tabel pelanggan yang sedang tampil (urutan baris ikut tabel).
    Format angka sama dengan dashboard: Recency dan Frequency bilangan bulat, Monetary dua desimal."""
    d = tabel[KOLOM_PELANGGAN].copy()
    for k in ("Recency", "Frequency", "Cluster", "CustomerID"):
        d[k] = _bulat_bila_utuh(d[k])
    d["Monetary"] = d["Monetary"].astype(float).round(2)
    d["Segmen"] = d["Segmen"].map(_aman_sel)
    return d.to_csv(index=False, float_format="%.2f").encode("utf-8")


def csv_ringkasan_segmen(profil: pd.DataFrame) -> bytes:
    """CSV profil per segmen (keluaran pipeline.profil_segmen). Angka dibulatkan dua desimal."""
    d = profil.reset_index().rename(columns={"Total": "Total Monetary"})
    d["Segmen"] = d["Segmen"].map(_aman_sel)
    for k in d.columns:
        if k not in ("Segmen", "Cluster", "Pelanggan"):
            d[k] = d[k].astype(float).round(2)
    return d.to_csv(index=False, float_format="%.2f").encode("utf-8")
