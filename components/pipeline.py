"""Pipeline analitik CustomerIQ: validasi CSV, pembersihan, RFM, dan segmentasi.

Aturan pembersihan dan perhitungan RFM meniru notebook analisis
(analisis/notebooks/CustomerIQ_RFM_KMeans.ipynb, bagian 2 dan 4) agar hasil data
baru konsisten dengan data latih. Modul ini tidak memakai Streamlit.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

FITUR = ["Recency", "Frequency", "Monetary"]
KOLOM_WAJIB = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]
KOLOM_OPSIONAL = ["Description", "Country"]
RANDOM_STATE = 42
POLA_KODE_PRODUK = r"\d{5}"


# ----------------------------------------------------------------------------
# Membaca dan memeriksa CSV
# ----------------------------------------------------------------------------
def baca_csv(data: bytes) -> pd.DataFrame:
    """Baca CSV dari bytes. Coba UTF-8 dulu, lalu latin1 (encoding dataset Online Retail)."""
    for enc in ("utf-8", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, dtype={"InvoiceNo": str, "StockCode": str})
        except UnicodeDecodeError:
            continue
    raise ValueError("File tidak bisa dibaca sebagai CSV (encoding tidak dikenali).")


def kolom_hilang(df: pd.DataFrame) -> list[str]:
    return [k for k in KOLOM_WAJIB if k not in df.columns]


def parse_tanggal(seri: pd.Series) -> pd.Series:
    """Ubah teks tanggal ke datetime. Format dataset Online Retail dicoba lebih dulu."""
    terbaik, jumlah = None, -1
    for fmt in ("%m/%d/%y %H:%M", "%m/%d/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        hasil = pd.to_datetime(seri, format=fmt, errors="coerce")
        if hasil.notna().sum() > jumlah:
            terbaik, jumlah = hasil, hasil.notna().sum()
        if jumlah == len(seri):
            break
    if jumlah < len(seri) * 0.5:  # format tidak umum: biarkan pandas menebak
        tebakan = pd.to_datetime(seri, errors="coerce")
        if tebakan.notna().sum() > jumlah:
            return tebakan
    return terbaik


def persen_kode_produk(df: pd.DataFrame) -> float:
    kode = df["StockCode"].astype(str)
    return float(kode.str.match(POLA_KODE_PRODUK).mean()) if len(kode) else 0.0


def audit_kualitas(df: pd.DataFrame) -> dict[str, Any]:
    """Ringkasan kualitas data mentah, sebelum dibersihkan."""
    inv = df["InvoiceNo"].astype(str)
    tanggal = parse_tanggal(df["InvoiceDate"].astype(str))
    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    harga = pd.to_numeric(df["UnitPrice"], errors="coerce")
    cust = pd.to_numeric(df["CustomerID"], errors="coerce")
    batal = inv.str.startswith("C")
    valid = (~batal) & (qty > 0) & (harga > 0)
    missing = pd.DataFrame({"kolom": df.columns, "kosong": df.isna().sum().to_numpy(),
                            "persen": (df.isna().mean() * 100).round(2).to_numpy()})
    return {
        "baris": len(df), "kolom": df.shape[1],
        "missing": missing,
        "duplikat": int(df.duplicated().sum()),
        "tanpa_customer_id": int(cust.isna().sum()),
        "pembatalan": int(batal.sum()),
        "qty_tidak_valid": int(((qty <= 0) & ~batal).sum() + qty.isna().sum()),
        "harga_tidak_valid": int((harga <= 0).sum() + harga.isna().sum()),
        "kode_non_produk": int((~df["StockCode"].astype(str).str.match(POLA_KODE_PRODUK)).sum()),
        "tanggal_gagal": int(tanggal.isna().sum()),
        "pelanggan_unik": int(cust.dropna().nunique()),
        "tanggal_awal": tanggal.min(), "tanggal_akhir": tanggal.max(),
        "nilai_transaksi": float((qty[valid] * harga[valid]).sum()),
        "dtypes": pd.DataFrame({"kolom": df.columns, "tipe": df.dtypes.astype(str).to_numpy()}),
    }


# ----------------------------------------------------------------------------
# Pembersihan (sama dengan notebook bagian 2)
# ----------------------------------------------------------------------------
def bersihkan(df_mentah: pd.DataFrame, terapkan_kode_produk: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kembalikan (data bersih, log tahap). Kebijakan pembatalan sama dengan saat pelatihan:
    baris berawalan C dibuang beserta pembelian pasangannya."""
    df = df_mentah.copy()
    log = [("Data mentah", len(df))]

    df = df.drop_duplicates()
    log.append(("Hapus duplikat", len(df)))

    if "Country" not in df.columns:
        df["Country"] = "Unknown"
    df["Country"] = df["Country"].fillna("Unknown")
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df["InvoiceDate"] = parse_tanggal(df["InvoiceDate"].astype(str))
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.dropna(subset=["CustomerID", "InvoiceDate", "UnitPrice", "Quantity"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    log.append(("Hapus data kosong (CustomerID, tanggal, harga, jumlah)", len(df)))

    if terapkan_kode_produk:
        df = df[df["StockCode"].str.match(POLA_KODE_PRODUK)]
        log.append(("Hapus kode non-produk (ongkir, diskon, biaya)", len(df)))

    batal = df[df["InvoiceNo"].str.startswith("C")].sort_values("InvoiceDate")
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log.append(("Hapus baris pembatalan dan nilai tidak valid", len(df)))

    # Pembelian pasangan pembatalan: pelanggan, produk, harga, jumlah sama, terjadi sebelum pembatalan.
    beli: dict[tuple, list] = {}
    urut = df.sort_values("InvoiceDate")
    for idx, c, s, p, q, t in zip(urut.index, urut["CustomerID"], urut["StockCode"],
                                   urut["UnitPrice"], urut["Quantity"], urut["InvoiceDate"]):
        beli.setdefault((c, s, p, q), []).append((t, idx))
    buang = []
    for c, s, p, q, t in zip(batal["CustomerID"], batal["StockCode"], batal["UnitPrice"],
                             batal["Quantity"], batal["InvoiceDate"]):
        daftar = beli.get((c, s, p, -q), [])
        for i in range(len(daftar) - 1, -1, -1):
            if daftar[i][0] <= t:
                buang.append(daftar.pop(i)[1])
                break
    df = df.drop(buang)
    log.append(("Hapus pembelian yang dibatalkan", len(df)))

    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    tabel = pd.DataFrame(log, columns=["tahap", "sisa_baris"])
    tabel["dibuang"] = -tabel["sisa_baris"].diff().fillna(0).astype(int)
    return df, tabel


# ----------------------------------------------------------------------------
# RFM (notebook bagian 4)
# ----------------------------------------------------------------------------
def hitung_rfm(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """RFM per pelanggan. Tanggal acuan = sehari setelah transaksi terakhir di dataset."""
    if df.empty:
        raise ValueError("Tidak ada transaksi valid setelah pembersihan.")
    acuan = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = df.groupby("CustomerID")
    rfm = pd.DataFrame({
        "Recency": (acuan - g["InvoiceDate"].max().dt.normalize()).dt.days,
        "Frequency": g["InvoiceNo"].nunique(),
        "Monetary": g["TotalPrice"].sum().round(2),
        "TotalQty": g["Quantity"].sum(),
    }).reset_index()
    rfm["AvgBasket"] = rfm["Monetary"] / rfm["Frequency"]
    return rfm, acuan


def skor_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Skor R, F, M (1 sampai 5, kuintil) dan segmen berbasis aturan, sama dengan notebook 4.2.
    Ini pembanding, bukan keluaran K-Means."""
    d = pd.DataFrame(index=rfm.index)
    if len(rfm) < 5:
        return d.assign(R=np.nan, F=np.nan, M=np.nan, SkorRFM="-", SegmenAturan="-")
    d["R"] = pd.qcut(rfm["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    d["F"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    d["M"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    def segmen(x):
        if x.R >= 4 and x.F >= 4: return "Champions"
        if x.R >= 3 and x.F >= 3: return "Loyal"
        if x.R >= 4: return "Baru / Potensial"
        if x.R <= 2 and x.F >= 3: return "Berisiko hilang"
        if x.R == 3: return "Perlu perhatian"
        return "Tidak aktif"

    d["SegmenAturan"] = d.apply(segmen, axis=1)
    d["SkorRFM"] = "R" + d["R"].astype(str) + " F" + d["F"].astype(str) + " M" + d["M"].astype(str)
    return d


def profil_segmen(df: pd.DataFrame) -> pd.DataFrame:
    """Profil tiap segmen dari nilai RFM asli. Indeks = nama segmen, urut dari pendapatan terbesar."""
    t = df.groupby("Segmen").agg(
        Cluster=("Cluster", "first"), Pelanggan=("CustomerID", "count"),
        Recency_mean=("Recency", "mean"), Recency_med=("Recency", "median"),
        Frequency_mean=("Frequency", "mean"), Frequency_med=("Frequency", "median"),
        Monetary_mean=("Monetary", "mean"), Monetary_med=("Monetary", "median"),
        Total=("Monetary", "sum"))
    t["%Pelanggan"] = t["Pelanggan"] / t["Pelanggan"].sum() * 100
    t["%Pendapatan"] = t["Total"] / t["Total"].sum() * 100
    return t.sort_values("Total", ascending=False)


def ringkasan_global(df: pd.DataFrame) -> dict[str, float]:
    return {
        "pelanggan": len(df), "transaksi": int(df["Frequency"].sum()), "pendapatan": float(df["Monetary"].sum()),
        "rata_belanja": float(df["Monetary"].mean()),
        "R_mean": float(df["Recency"].mean()), "F_mean": float(df["Frequency"].mean()), "M_mean": float(df["Monetary"].mean()),
        "R_med": float(df["Recency"].median()), "F_med": float(df["Frequency"].median()), "M_med": float(df["Monetary"].median()),
    }


# ----------------------------------------------------------------------------
# Segmentasi: model terlatih
# ----------------------------------------------------------------------------
def segmentasi_model_terlatih(rfm: pd.DataFrame, svc) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Beri cluster ke tiap pelanggan memakai PredictionService (preprocessing ada di dalam model)."""
    hasil = svc.predict_batch(rfm[FITUR].to_dict("records"))
    out = rfm.copy()
    out["Cluster"] = [h["cluster"] for h in hasil]
    out["Segmen"] = [h["segmen"] for h in hasil]
    out["DekatBatas"] = [h["dekat_batas"] for h in hasil]

    luar = {f: float(((rfm[f] < svc.rentang[f]["min"]) | (rfm[f] > svc.rentang[f]["max"])).mean() * 100) for f in FITUR}
    ruang = svc.model.named_steps["prep"].transform(rfm[FITUR].to_numpy(float))
    sil = None
    if out["Cluster"].nunique() > 1 and len(out) > out["Cluster"].nunique():
        sil = float(silhouette_score(ruang, out["Cluster"], sample_size=min(len(out), 10000), random_state=RANDOM_STATE))
    info = {"di_luar_rentang_persen": luar, "silhouette_data_ini": sil,
            "dekat_batas_persen": float(out["DekatBatas"].mean() * 100)}
    return out, info


# ----------------------------------------------------------------------------
# Segmentasi: model custom (latih baru)
# ----------------------------------------------------------------------------
def _buat_pipeline(k: int, n_init: int) -> Pipeline:
    prep = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
    return Pipeline([("prep", prep), ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=RANDOM_STATE))])


def evaluasi_k(rfm: pd.DataFrame, k_maks: int = 8) -> pd.DataFrame:
    """Inertia (elbow), silhouette, Davies-Bouldin, dan Calinski-Harabasz untuk K = 2 sampai k_maks."""
    X = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit_transform(rfm[FITUR].to_numpy(float))
    baris = []
    for k in range(2, min(k_maks, len(rfm) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        lab = km.labels_
        baris.append({"K": k, "inertia": float(km.inertia_),
                      "silhouette": float(silhouette_score(X, lab, sample_size=min(len(X), 10000), random_state=RANDOM_STATE)),
                      "davies_bouldin": float(davies_bouldin_score(X, lab)),
                      "calinski_harabasz": float(calinski_harabasz_score(X, lab)),
                      "cluster_terkecil_pct": float(np.bincount(lab).min() / len(lab) * 100)})
    return pd.DataFrame(baris)


def usulkan_nama(profil: pd.DataFrame) -> dict[int, str]:
    """Usulan nama segmen dari median RFM asli (aturan notebook fungsi beri_nama, diperluas untuk K lain).
    Ini label manual yang harus ditinjau, bukan keluaran K-Means. Indeks profil = nomor cluster."""
    nama, sisa = {}, list(profil.index)
    vip = profil["Monetary_med"].idxmax(); nama[vip] = "VIP"; sisa.remove(vip)
    if sisa:
        mati = profil.loc[sisa, "Recency_med"].idxmax(); nama[mati] = "Tidak aktif"; sisa.remove(mati)
    if len(sisa) == 1:
        nama[sisa[0]] = "Menengah"
    elif len(sisa) >= 2:
        setia = profil.loc[sisa, "Frequency_med"].idxmax(); nama[setia] = "Setia"; sisa.remove(setia)
        if len(sisa) == 1:
            nama[sisa[0]] = "Pemula aktif"
        else:
            for i, c in enumerate(profil.loc[sisa].sort_values("Monetary_med", ascending=False).index, 1):
                nama[c] = f"Menengah {i}"
    return {int(k): v for k, v in nama.items()}


def latih_custom(rfm: pd.DataFrame, k: int) -> tuple[Pipeline, pd.DataFrame, dict[int, str], pd.DataFrame]:
    """Latih model baru pada data yang diunggah. Kembalikan (model, rfm+Cluster, usulan nama, evaluasi K)."""
    if len(rfm) < 30:
        raise ValueError(f"Segmentasi custom butuh minimal 30 pelanggan; dataset ini hanya {len(rfm)}.")
    if not 2 <= k < len(rfm):
        raise ValueError("Jumlah cluster harus minimal 2 dan lebih kecil dari jumlah pelanggan.")
    evaluasi = evaluasi_k(rfm)
    model = _buat_pipeline(k, n_init=20).fit(rfm[FITUR].to_numpy(float))
    out = rfm.copy()
    out["Cluster"] = model.predict(rfm[FITUR].to_numpy(float))
    tmp = out.assign(Segmen=out["Cluster"].astype(str))
    prof = profil_segmen(tmp).reset_index(drop=True).set_index("Cluster")
    return model, out, usulkan_nama(prof), evaluasi
