"""Memilih dan memuat model prediksi berdasarkan run di SQLite. Tidak memakai Streamlit.

Satu run = satu model (terlatih bawaan atau custom hasil Data Upload). Modul ini memastikan model yang dimuat
benar-benar milik run yang dipilih, lalu memeriksa bahwa model itu memang menghasilkan cluster dan nama segmen yang
tersimpan untuk run tersebut (artinya preprocessing, scaler, dan label sama dengan saat pelatihan).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.services.prediction_service import ArtifactTidakValid, PredictionService
from components import config, database, pipeline

MODE_TEKS = {"pretrained": "Model terlatih", "custom": "Model custom"}


def akar_model() -> Path:
    """Folder induk models/custom/ (model custom). Produksi: CUSTOMERIQ_DATA_DIR; lokal: folder proyek.
    CUSTOMERIQ_MODEL_ROOT (dipakai saat pengujian) menggantikan keduanya. Lihat components/config.py."""
    return config.custom_root()


def akar_bawaan() -> Path:
    """Folder induk models/ yang berisi model terlatih bawaan. Selalu folder proyek (repositori)."""
    return config.bundled_root()


def jalur_artifact(run: dict[str, Any]) -> Path:
    """Lokasi file model sebuah run: model terlatih dari repositori, model custom dari folder data."""
    rel = str(run.get("model_path") or "").replace("\\", "/")
    return (akar_bawaan() if run.get("mode") == "pretrained" else akar_model()) / rel


@dataclass(frozen=True)
class ModelRun:
    run: dict[str, Any]
    svc: PredictionService
    pelanggan: pd.DataFrame            # pelanggan milik run ini (data latih bagi model custom)

    @property
    def mode_teks(self) -> str:
        return MODE_TEKS[self.run["mode"]]

    @property
    def judul(self) -> str:
        return f"Run {self.run['run_id']}: {self.run['nama']}"


def daftar_model() -> pd.DataFrame:
    """Semua run sebagai pilihan model (terbaru lebih dulu): run_id, nama, mode, n_cluster."""
    runs = database.daftar_run() if database.stempel() else pd.DataFrame()
    if runs.empty:
        return pd.DataFrame(columns=["run_id", "nama", "mode", "n_cluster"])
    return runs[["run_id", "nama", "mode", "n_cluster"]].reset_index(drop=True)


def label_pilihan(run_id: int, nama: str, mode: str) -> str:
    return f"Run {run_id}: {nama} ({MODE_TEKS.get(mode, mode).lower()})"


def jejak_artifact(run_id: int) -> tuple:
    """Penanda file model run ini (lokasi, ukuran, waktu ubah). Dipakai sebagai kunci cache agar file yang
    berubah atau hilang tidak dilayani dari cache lama."""
    run = database.ambil_run(run_id)
    if run is None:
        return (int(run_id), None)
    rel = str(run.get("model_path") or "")
    path = jalur_artifact(run)

    def _stat(p: Path):
        try:
            st = p.stat()
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None
    return (int(run_id), rel, _stat(path), _stat(path.with_suffix(".json")))


def muat_model_run(run_id: int) -> ModelRun:
    """Muat model milik run_id. Melempar ValueError bila run tidak ada dan ArtifactTidakValid bila model
    hilang, rusak, atau tidak cocok dengan data run."""
    run = database.ambil_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} tidak ditemukan di database.")
    df = database.muat_pelanggan(run_id)
    if df.empty:
        raise ValueError(f"Run {run_id} tidak berisi pelanggan.")

    rentang = None
    if run["mode"] == "custom":       # model custom tidak menyimpan rentang data latih; ambil dari data latihnya
        rentang = {f: {"min": float(df[f].min()), "max": float(df[f].max())} for f in pipeline.FITUR}
    svc = PredictionService.dari_run(run, rentang=rentang, root=akar_model(), root_bawaan=akar_bawaan())
    _cek_konsisten(run, svc, df)
    return ModelRun(run=run, svc=svc, pelanggan=df)


def _cek_konsisten(run: dict[str, Any], svc: PredictionService, df: pd.DataFrame) -> None:
    """Model + label harus menghasilkan persis cluster dan nama segmen yang tersimpan untuk run ini."""
    ok_label = df["Cluster"].map(svc.label)
    salah_label = int((ok_label != df["Segmen"]).sum())
    if salah_label:
        raise ArtifactTidakValid(f"Run {run['run_id']}: {salah_label} pelanggan punya nama segmen yang tidak sesuai pemetaan "
                                 "label model. Model dan data run tidak konsisten.")
    pred = svc.model.predict(df[pipeline.FITUR].to_numpy(float))
    salah = int((pred != df["Cluster"].to_numpy()).sum())
    if salah:
        raise ArtifactTidakValid(f"Run {run['run_id']}: model menghasilkan cluster berbeda untuk {salah} dari {len(df)} pelanggan "
                                 "dibanding hasil tersimpan. File model bukan model run ini atau preprocessing-nya berubah.")
