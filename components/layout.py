"""Komponen tampilan bersama: header halaman, sidebar, kartu, dan akses data run aktif."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from components import database, metrics, pipeline, styles

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"


@st.cache_data
def muat_metadata() -> dict | None:
    """Baca metadata model hasil training. None bila file belum ada."""
    if not METADATA_PATH.exists():
        return None
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Persiapan halaman
# ----------------------------------------------------------------------------
def _siapkan_db() -> None:
    if database.stempel() == 0 or not st.session_state.get("_db_siap"):
        st.session_state["_db_siap"] = database.siapkan_data_awal()


def siapkan_halaman() -> None:
    """Pasang CSS dan pastikan database siap (diisi dari hasil notebook pada penggunaan pertama)."""
    st.html(styles.css())
    _siapkan_db()


def header_halaman(judul: str, deskripsi: str) -> None:
    st.title(judul)
    st.caption(deskripsi)


def kartu(nama: str):
    """Kartu putih berisi grafik atau tabel. `nama` harus unik di dalam halaman."""
    return st.container(key=f"ciqcard_{nama}")


# ----------------------------------------------------------------------------
# Run (dataset) aktif
# ----------------------------------------------------------------------------
def set_run_aktif(run_id: int) -> None:
    """Jadikan run ini aktif. Kunci widget sidebar diganti agar pilihannya ikut berubah."""
    st.session_state["run_id_aktif"] = int(run_id)
    st.session_state["versi_pilih"] = st.session_state.get("versi_pilih", 0) + 1


def _run_id_aktif(runs: pd.DataFrame) -> int:
    pilihan = st.session_state.get("run_id_aktif")
    return int(pilihan) if pilihan in set(runs["run_id"]) else int(runs["run_id"].max())


@st.cache_data(show_spinner=False)
def _muat_pelanggan(run_id: int, versi_db: int) -> pd.DataFrame:
    df = database.muat_pelanggan(run_id)
    return pd.concat([df, pipeline.skor_rfm(df).reset_index(drop=True)], axis=1)


@st.cache_data(show_spinner=False)
def muat_bulanan(run_id: int, versi_db: int) -> pd.DataFrame:
    return database.muat_bulanan(run_id)


def bulanan_aktif(run_id: int) -> pd.DataFrame:
    return muat_bulanan(run_id, database.stempel())


def data_aktif() -> tuple[dict, pd.DataFrame]:
    """Run aktif beserta tabel pelanggannya. Bila belum ada data, tampilkan keadaan kosong dan hentikan halaman."""
    runs = database.daftar_run() if database.stempel() else pd.DataFrame(columns=["run_id"])
    if runs.empty:
        metrics.keadaan_kosong(
            "Belum ada hasil segmentasi",
            "Buka halaman Data Upload, unggah dataset transaksi, lalu proses dan simpan hasilnya. "
            "Folder analisis/notebooks/customeriq_output juga belum berisi rfm_clustered.csv.")
        st.stop()
    rid = _run_id_aktif(runs)
    run = database.ambil_run(rid)
    df = _muat_pelanggan(rid, database.stempel())
    if df.empty:
        metrics.keadaan_kosong("Run ini tidak berisi pelanggan", "Pilih run lain di sidebar atau proses ulang dataset.")
        st.stop()
    return run, df


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def _ganti_run(kunci: str) -> None:
    st.session_state["run_id_aktif"] = int(st.session_state[kunci])


def sidebar_info() -> None:
    """Merek, pemilih dataset aktif, dan status model. Tampil di semua halaman (menu dari st.navigation ada di atasnya)."""
    st.sidebar.markdown(f'<div style="font-size:.8rem;color:{styles.TEKS_REDUP};margin:.2rem 0 .8rem 0">Segmentasi pelanggan dengan RFM dan K-Means</div>',
                        unsafe_allow_html=True)
    _siapkan_db()
    runs = database.daftar_run() if database.stempel() else pd.DataFrame()
    if not runs.empty:
        ids = [int(i) for i in runs["run_id"]]
        nama = dict(zip(ids, runs["nama"]))
        aktif = _run_id_aktif(runs)
        kunci = f"pilih_run_{st.session_state.get('versi_pilih', 0)}"
        st.sidebar.selectbox("Dataset aktif", ids, index=ids.index(aktif), key=kunci,
                             format_func=lambda i: f"Run {i}: {nama[i]}", on_change=_ganti_run, args=(kunci,),
                             help="Semua halaman membaca hasil dari run yang dipilih di sini.")
        r = runs[runs["run_id"] == aktif].iloc[0]
        st.sidebar.caption(f"{'Model terlatih' if r['mode'] == 'pretrained' else 'Model custom'}, "
                           f"{metrics.angka(r['n_pelanggan'])} pelanggan, {int(r['n_cluster'])} segmen")

    st.sidebar.divider()
    meta = muat_metadata()
    if meta is None:
        st.sidebar.warning("Model belum ditemukan di folder models/. Jalankan notebook sampai bagian 17.")
        return
    st.sidebar.caption(f"Model: {meta['nama_model']} v{meta['versi']}")
    st.sidebar.caption(f"{meta['n_clusters']} segmen: " + ", ".join(meta["label_cluster"].values()))
