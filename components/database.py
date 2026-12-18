"""Penyimpanan SQLite CustomerIQ: customers, transactions, segmentation_runs, customer_segments.

Satu sumber data untuk semua halaman. Tidak memakai Streamlit.
Lokasi database ditentukan components/config.py: CUSTOMERIQ_DB (pengujian), atau $CUSTOMERIQ_DATA_DIR/customeriq.db
(produksi), atau database/customeriq.db di dalam proyek (lokal).
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from components import config

ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_BASELINE = ROOT_DIR / "analisis" / "notebooks" / "customeriq_output" / "rfm_clustered.csv"
CSV_ELBOW = ROOT_DIR / "analisis" / "notebooks" / "customeriq_output" / "perbandingan_eksperimen.csv"
META_PATH = ROOT_DIR / "models" / "model_metadata.json"

SKEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    country TEXT
);
CREATE TABLE IF NOT EXISTS segmentation_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    nama TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('pretrained', 'custom')),
    sumber TEXT,
    dibuat_pada TEXT NOT NULL,
    tanggal_acuan TEXT,
    n_pelanggan INTEGER NOT NULL,
    n_invoice INTEGER NOT NULL,
    n_baris_transaksi INTEGER NOT NULL DEFAULT 0,
    n_cluster INTEGER NOT NULL,
    silhouette REAL,
    model_versi TEXT,
    model_path TEXT,
    label_json TEXT,
    evaluasi_json TEXT,
    catatan TEXT
);
CREATE TABLE IF NOT EXISTS customer_segments (
    run_id INTEGER NOT NULL REFERENCES segmentation_runs(run_id) ON DELETE CASCADE,
    customer_id INTEGER NOT NULL,
    recency REAL NOT NULL,
    frequency REAL NOT NULL,
    monetary REAL NOT NULL,
    total_qty REAL,
    avg_basket REAL,
    cluster INTEGER NOT NULL,
    segmen TEXT NOT NULL,
    PRIMARY KEY (run_id, customer_id)
);
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES segmentation_runs(run_id) ON DELETE CASCADE,
    invoice_no TEXT NOT NULL,
    stock_code TEXT,
    customer_id INTEGER NOT NULL,
    quantity REAL NOT NULL,
    unit_price REAL NOT NULL,
    invoice_date TEXT NOT NULL,
    country TEXT
);
CREATE INDEX IF NOT EXISTS idx_trx_run_tgl ON transactions (run_id, invoice_date);
CREATE INDEX IF NOT EXISTS idx_trx_run_cust ON transactions (run_id, customer_id);
"""


def jalur_db() -> Path:
    return config.db_path()


@contextmanager
def koneksi() -> Iterator[sqlite3.Connection]:
    path = jalur_db()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def stempel() -> int:
    """Berubah setiap database ditulis. Dipakai sebagai kunci cache."""
    p = jalur_db()
    return p.stat().st_mtime_ns if p.exists() else 0


def inisialisasi() -> None:
    with koneksi() as con:
        con.executescript(SKEMA)


# ----------------------------------------------------------------------------
# Baca
# ----------------------------------------------------------------------------
def daftar_run() -> pd.DataFrame:
    inisialisasi()
    with koneksi() as con:
        return pd.read_sql_query("SELECT * FROM segmentation_runs ORDER BY run_id DESC", con)


def ambil_run(run_id: int) -> dict[str, Any] | None:
    with koneksi() as con:
        con.row_factory = sqlite3.Row
        r = con.execute("SELECT * FROM segmentation_runs WHERE run_id = ?", (int(run_id),)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["label"] = {int(k): v for k, v in json.loads(d["label_json"] or "{}").items()}
    d["evaluasi"] = json.loads(d["evaluasi_json"] or "{}")
    return d


def muat_pelanggan(run_id: int) -> pd.DataFrame:
    """Tabel pelanggan satu run, dengan nama kolom yang sama dengan pipeline (CustomerID, Recency, ...)."""
    with koneksi() as con:
        df = pd.read_sql_query(
            "SELECT customer_id AS CustomerID, recency AS Recency, frequency AS Frequency, monetary AS Monetary, "
            "total_qty AS TotalQty, avg_basket AS AvgBasket, cluster AS Cluster, segmen AS Segmen "
            "FROM customer_segments WHERE run_id = ?", con, params=(int(run_id),))
    return df


def muat_bulanan(run_id: int) -> pd.DataFrame:
    """Pendapatan dan jumlah invoice per bulan dari transaksi run ini. Kosong bila transaksi tidak disimpan."""
    with koneksi() as con:
        df = pd.read_sql_query(
            "SELECT substr(invoice_date, 1, 7) AS bulan, SUM(quantity * unit_price) AS pendapatan, "
            "COUNT(DISTINCT invoice_no) AS invoice, MAX(invoice_date) AS terakhir "
            "FROM transactions WHERE run_id = ? GROUP BY bulan ORDER BY bulan", con, params=(int(run_id),))
    return df


def muat_transaksi_pelanggan(run_id: int, customer_id: int, batas: int = 10) -> pd.DataFrame:
    with koneksi() as con:
        return pd.read_sql_query(
            "SELECT invoice_no AS Invoice, MIN(invoice_date) AS Tanggal, SUM(quantity) AS Jumlah_barang, "
            "SUM(quantity * unit_price) AS Total FROM transactions WHERE run_id = ? AND customer_id = ? "
            "GROUP BY invoice_no ORDER BY Tanggal DESC LIMIT ?", con, params=(int(run_id), int(customer_id), batas))


def run_pretrained_pertama() -> dict[str, Any] | None:
    """Run model terlatih tertua (baseline hasil notebook). Jadi acuan elbow dan populasi pembanding."""
    with koneksi() as con:
        r = con.execute("SELECT run_id FROM segmentation_runs WHERE mode = 'pretrained' ORDER BY run_id LIMIT 1").fetchone()
    return ambil_run(r[0]) if r else None


# ----------------------------------------------------------------------------
# Tulis
# ----------------------------------------------------------------------------
def simpan_run(meta: dict[str, Any], pelanggan: pd.DataFrame, transaksi: pd.DataFrame | None = None) -> int:
    """Simpan satu run lengkap dalam satu transaksi database. Tidak menimpa run yang sudah ada."""
    inisialisasi()
    with koneksi() as con:
        cur = con.execute(
            "INSERT INTO segmentation_runs (nama, mode, sumber, dibuat_pada, tanggal_acuan, n_pelanggan, n_invoice, "
            "n_baris_transaksi, n_cluster, silhouette, model_versi, model_path, label_json, evaluasi_json, catatan) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (meta["nama"], meta["mode"], meta.get("sumber"), datetime.now().isoformat(timespec="seconds"),
             meta.get("tanggal_acuan"), len(pelanggan), int(pelanggan["Frequency"].sum()),
             0 if transaksi is None else len(transaksi), int(pelanggan["Cluster"].nunique()),
             meta.get("silhouette"), meta.get("model_versi"), meta.get("model_path"),
             json.dumps(meta.get("label", {}), ensure_ascii=False),
             json.dumps(meta.get("evaluasi", {}), ensure_ascii=False, default=float), meta.get("catatan")))
        run_id = int(cur.lastrowid)

        kolom = ["CustomerID", "Recency", "Frequency", "Monetary", "TotalQty", "AvgBasket", "Cluster", "Segmen"]
        d = pelanggan.copy()
        for k in ("TotalQty", "AvgBasket"):
            if k not in d:
                d[k] = None
        con.executemany(
            "INSERT INTO customer_segments (run_id, customer_id, recency, frequency, monetary, total_qty, avg_basket, "
            "cluster, segmen) VALUES (?,?,?,?,?,?,?,?,?)",
            [(run_id, int(r[0]), float(r[1]), float(r[2]), float(r[3]),
              None if pd.isna(r[4]) else float(r[4]), None if pd.isna(r[5]) else float(r[5]), int(r[6]), str(r[7]))
             for r in d[kolom].itertuples(index=False, name=None)])

        if transaksi is not None and len(transaksi):
            negara = (transaksi.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0]))
            con.executemany("INSERT OR IGNORE INTO customers (customer_id, country) VALUES (?,?)",
                            [(int(k), v) for k, v in negara.items()])
            tgl = transaksi["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
            con.executemany(
                "INSERT INTO transactions (run_id, invoice_no, stock_code, customer_id, quantity, unit_price, "
                "invoice_date, country) VALUES (?,?,?,?,?,?,?,?)",
                zip([run_id] * len(transaksi), transaksi["InvoiceNo"], transaksi["StockCode"],
                    transaksi["CustomerID"].astype(int), transaksi["Quantity"].astype(float),
                    transaksi["UnitPrice"].astype(float), tgl, transaksi["Country"]))
        else:
            con.executemany("INSERT OR IGNORE INTO customers (customer_id, country) VALUES (?, NULL)",
                            [(int(c),) for c in pelanggan["CustomerID"]])
    return run_id


def hapus_run(run_id: int) -> None:
    with koneksi() as con:
        con.execute("DELETE FROM segmentation_runs WHERE run_id = ?", (int(run_id),))


# ----------------------------------------------------------------------------
# Data awal: hasil notebook (model terlatih, dataset Online Retail Kaggle)
# ----------------------------------------------------------------------------
def _elbow_dari_notebook(preprocessing: str) -> list[dict[str, float]]:
    if not CSV_ELBOW.exists():
        return []
    d = pd.read_csv(CSV_ELBOW)
    d = d[d["eksperimen"] == preprocessing].sort_values("K")
    return [{"K": int(r["K"]), "inertia": float(r["inertia"]), "silhouette": float(r["silhouette"]),
             "davies_bouldin": float(r["davies_bouldin"]), "calinski_harabasz": float(r["calinski_harabasz"]),
             "stabilitas_ari": float(r["stabilitas_ari"]), "cluster_terkecil_pct": float(r["cluster_terkecil_%"])}
            for _, r in d.iterrows()]


_KUNCI_DATA_AWAL = threading.Lock()


def siapkan_data_awal() -> bool:
    """Buat skema, lalu isi run pertama dari hasil notebook bila database masih kosong.
    Mengembalikan True bila sudah ada setidaknya satu run.

    Sesi Streamlit berjalan di thread terpisah dalam satu proses. Tanpa kunci, dua sesi pertama pada database baru
    (misalnya volume produksi yang masih kosong) bisa sama-sama melihat database kosong dan mengisi run bawaan dua kali.
    """
    inisialisasi()
    with _KUNCI_DATA_AWAL:
        return _isi_data_awal()


def _isi_data_awal() -> bool:
    with koneksi() as con:
        if con.execute("SELECT COUNT(*) FROM segmentation_runs").fetchone()[0] > 0:
            return True
    if not (CSV_BASELINE.exists() and META_PATH.exists()):
        return False

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    d = pd.read_csv(CSV_BASELINE)
    kolom = ["CustomerID", "Recency", "Frequency", "Monetary", "TotalQty", "AvgBasket", "Cluster", "Segmen"]
    acuan = re.search(r"\d{4}-\d{2}-\d{2}", meta.get("catatan_recency", ""))
    mv = meta["metrik_validasi"]
    evaluasi = {
        "preprocessing": meta["preprocessing"], "k_terpilih": meta["n_clusters"],
        "metrik": {"silhouette": mv["silhouette"], "davies_bouldin": mv["davies_bouldin"],
                   "calinski_harabasz": mv["calinski_harabasz"], "stabilitas_ari": mv["stabilitas_ari"],
                   "cluster_terkecil_pct": mv["cluster_terkecil_persen"]},
        "elbow": _elbow_dari_notebook(meta["preprocessing"]),
        "catatan_k": ("K=3 dan K=4 hampir sama pada metrik matematis (silhouette sekitar 0,34). K=4 dipilih karena "
                      "memecah kelompok menengah menjadi dua perilaku yang butuh tindakan berbeda: baru belanja "
                      "tetapi baru sekitar 2 kali, dan lebih sering belanja tetapi mulai menjauh. K=3 tetap alternatif yang sah."),
    }
    return bool(simpan_run({
        "nama": "Model terlatih: Online Retail (hasil notebook)", "mode": "pretrained",
        "sumber": "Online Retail, Kaggle (Des 2010 sampai Des 2011), hasil notebook",
        "tanggal_acuan": acuan.group(0) if acuan else None, "silhouette": mv["silhouette"],
        "model_versi": meta["versi"], "model_path": "models/model_kmeans.pkl",
        "label": meta["label_cluster"], "evaluasi": evaluasi,
        "catatan": "Data awal dari rfm_clustered.csv. Transaksi per baris tidak disimpan; proses ulang Online_Retail.csv di Data Upload untuk tren bulanan.",
    }, d[kolom]))
