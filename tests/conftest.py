"""Fixture bersama: project sementara berisi database kosong, salinan model terlatih, dan pembuat run custom.

Semua berkas ditulis ke folder sementara. Folder database/ dan models/ asli tidak disentuh.
"""
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from components import database, pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def _penyimpanan_terisolasi(tmp_path, monkeypatch):
    """Tiap tes memakai folder data sementara (tata letak produksi), jadi tidak ada tes yang menulis ke database/ atau
    models/custom/ asli, atau ke volume bila suite dijalankan di mesin yang punya CUSTOMERIQ_DATA_DIR. Fixture lain dan
    tes di test_storage_config.py mengganti variabel ini bila butuh."""
    for nama in ("CUSTOMERIQ_DB", "CUSTOMERIQ_MODEL_ROOT", "RAILWAY_SERVICE_ID", "RAILWAY_PROJECT_ID",
                 "RAILWAY_VOLUME_MOUNT_PATH"):
        monkeypatch.delenv(nama, raising=False)
    monkeypatch.setenv("CUSTOMERIQ_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture()
def lingkungan(tmp_path, monkeypatch):
    """Folder project sementara: models/ berisi salinan model terlatih, database SQLite baru berisi run 1 (bawaan)."""
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    akar = tmp_path / "proj"
    (akar / "models" / "custom").mkdir(parents=True)
    for nama in ("model_kmeans.pkl", "model_metadata.json"):
        shutil.copy(ROOT / "models" / nama, akar / "models" / nama)
    monkeypatch.setenv("CUSTOMERIQ_DB", str(akar / "uji.db"))
    monkeypatch.setenv("CUSTOMERIQ_MODEL_ROOT", str(akar))
    assert database.siapkan_data_awal()
    return akar


@pytest.fixture()
def buat_run_custom(lingkungan):
    """Latih model custom pada data berbeda dari data latih bawaan, simpan artifact dan run persis seperti
    pages/5_Data_Upload.py (pkl + json di models/custom/, satu baris run + pelanggan di SQLite)."""
    akar = lingkungan

    def _buat(k: int = 3, seed: int = 1, nama: str | None = None, n: int = 500) -> SimpleNamespace:
        dasar = database.muat_pelanggan(1).sample(n, random_state=seed)
        rfm = dasar[["CustomerID", "Recency", "Frequency", "Monetary"]].copy().reset_index(drop=True)
        rfm["Recency"] = (rfm["Recency"] * 0.4 + 3).round()
        rfm["Frequency"] = (rfm["Frequency"] * 1.5).round().clip(lower=1)
        rfm["Monetary"] = rfm["Monetary"] * 2.5 + seed
        model, out, usulan, evalk = pipeline.latih_custom(rfm, k)
        seg = out.assign(Segmen=out["Cluster"].map(usulan))

        cap = f"uji_k{k}_s{seed}"
        pkl = akar / "models" / "custom" / f"model_custom_{cap}.pkl"
        joblib.dump(model, pkl)
        label = {str(c): v for c, v in usulan.items()}
        pkl.with_suffix(".json").write_text(json.dumps({
            "nama_model": nama or f"Custom K={k}", "dilatih_pada": cap, "fitur": pipeline.FITUR, "n_clusters": k,
            "preprocessing": "log1p + StandardScaler", "random_state": pipeline.RANDOM_STATE, "label_cluster": label,
            "sha256_model": hashlib.sha256(pkl.read_bytes()).hexdigest(),
            "versi_library": {"python": platform.python_version(), "scikit-learn": sklearn.__version__}}), encoding="utf-8")
        baris = evalk[evalk["K"] == k].iloc[0]
        run_id = database.simpan_run({
            "nama": nama or f"Custom K={k} seed {seed}", "mode": "custom", "sumber": "uji", "tanggal_acuan": "2011-12-10",
            "model_versi": f"custom-{cap}", "model_path": str(pkl.relative_to(akar)), "label": label,
            "silhouette": float(baris["silhouette"]),
            "evaluasi": {"preprocessing": "log1p + StandardScaler", "k_terpilih": k, "metrik": {"silhouette": float(baris["silhouette"])}}},
            seg)
        return SimpleNamespace(run_id=run_id, pkl=pkl, sidecar=pkl.with_suffix(".json"), model=model, seg=seg, label=usulan,
                               k=k, rfm=rfm, nama=nama or f"Custom K={k} seed {seed}")
    return _buat


def ubah_run(run_id: int, **kolom) -> None:
    """Ubah kolom satu run langsung di SQLite (mensimulasikan database yang tidak konsisten)."""
    with database.koneksi() as con:
        for k, v in kolom.items():
            con.execute(f"UPDATE segmentation_runs SET {k} = ? WHERE run_id = ?", (v, run_id))
