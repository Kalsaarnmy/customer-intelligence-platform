"""Lokasi penyimpanan CustomerIQ: satu sumber untuk database SQLite dan artifact model custom. Tidak memakai Streamlit.

Dua mode, dipilih lewat variabel lingkungan CUSTOMERIQ_DATA_DIR:

  Tidak diatur (pengembangan lokal, tata letak lama tetap sama):
      <proyek>/database/customeriq.db
      <proyek>/models/custom/model_custom_<cap>.pkl|.json

  Diatur, misalnya /data (produksi, volume persisten Railway):
      $CUSTOMERIQ_DATA_DIR/customeriq.db
      $CUSTOMERIQ_DATA_DIR/models/custom/model_custom_<cap>.pkl|.json
      $CUSTOMERIQ_DATA_DIR/uploads/            (disiapkan, belum dipakai: unggahan CSV hanya diproses di memori)

Model terlatih bawaan (models/model_kmeans.pkl + model_metadata.json) dan data awal notebook selalu dibaca dari
dalam repositori, bukan dari folder data, sehingga tidak pernah ditimpa atau terhapus oleh volume.

Kolom model_path di SQLite menyimpan path relatif ("models/custom/..."). Path itu dihitung terhadap custom_root(),
jadi bentuknya sama di lokal maupun produksi dan skema database tidak berubah.

Pengganti yang lebih spesifik (dipakai pengujian) menang atas CUSTOMERIQ_DATA_DIR:
    CUSTOMERIQ_DB          lokasi file database
    CUSTOMERIQ_MODEL_ROOT  folder yang berisi models/ (model bawaan dan custom)
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

ENV_DATA_DIR = "CUSTOMERIQ_DATA_DIR"
ENV_DB = "CUSTOMERIQ_DB"
ENV_MODEL_ROOT = "CUSTOMERIQ_MODEL_ROOT"

NAMA_DB = "customeriq.db"


class StorageError(RuntimeError):
    """Folder penyimpanan salah konfigurasi, tidak ada, atau tidak bisa ditulis."""


def _env(nama: str) -> str | None:
    nilai = os.environ.get(nama, "").strip()
    return nilai or None


# ----------------------------------------------------------------------------
# Lokasi
# ----------------------------------------------------------------------------
def data_dir() -> Path | None:
    """Folder data persisten dari CUSTOMERIQ_DATA_DIR, atau None bila tidak diatur (mode lokal)."""
    nilai = _env(ENV_DATA_DIR)
    return Path(nilai).expanduser().resolve() if nilai else None


def db_path() -> Path:
    if (khusus := _env(ENV_DB)):
        return Path(khusus)
    if (dd := data_dir()) is not None:
        return dd / NAMA_DB
    return ROOT_DIR / "database" / NAMA_DB


def custom_root() -> Path:
    """Folder yang berisi models/custom/ (tempat model custom ditulis dan dibaca)."""
    if (khusus := _env(ENV_MODEL_ROOT)):
        return Path(khusus)
    return data_dir() or ROOT_DIR


def bundled_root() -> Path:
    """Folder yang berisi models/model_kmeans.pkl bawaan. Selalu repositori, kecuali diganti pengujian."""
    if (khusus := _env(ENV_MODEL_ROOT)):
        return Path(khusus)
    return ROOT_DIR


def custom_models_dir() -> Path:
    return custom_root() / "models" / "custom"


def uploads_dir() -> Path | None:
    dd = data_dir()
    return dd / "uploads" if dd is not None else None


# ----------------------------------------------------------------------------
# Pemeriksaan dan pembuatan folder
# ----------------------------------------------------------------------------
def _di_railway() -> bool:
    return bool(_env("RAILWAY_SERVICE_ID") or _env("RAILWAY_PROJECT_ID"))


def _cek_volume_railway(dd: Path) -> None:
    """Di Railway, folder data harus berada di dalam volume yang terpasang. Tanpa itu data hilang setiap deploy,
    dan itu tidak terlihat sampai terlambat, jadi dihentikan dengan pesan jelas."""
    if not _di_railway():
        return
    mount = _env("RAILWAY_VOLUME_MOUNT_PATH")
    if mount is None:
        raise StorageError(
            f"{ENV_DATA_DIR}={dd} diatur, tetapi service Railway ini tidak punya volume. Data akan hilang setiap deploy. "
            f"Pasang volume ke service (mount path {dd}) lalu deploy ulang.")
    mp = Path(mount).resolve()
    if dd != mp and mp not in dd.parents:
        raise StorageError(
            f"{ENV_DATA_DIR}={dd} berada di luar volume Railway ({mp}). Data di sana akan hilang setiap deploy. "
            f"Samakan {ENV_DATA_DIR} dengan mount path volume.")


def _pastikan_bisa_ditulis(folder: Path) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".tulis_", delete=True):
            pass
    except OSError as e:
        saran = ""
        if data_dir() is not None:
            saran = (" Di Railway, volume dimount sebagai root; bila service berjalan sebagai user non-root, "
                     "atur RAILWAY_RUN_UID=0.")
        raise StorageError(f"Folder penyimpanan tidak bisa dipakai: {folder} ({type(e).__name__}: {e}).{saran}") from e


def ensure_storage() -> dict[str, Path | None]:
    """Buat folder penyimpanan yang dibutuhkan dan pastikan bisa ditulis. Tidak pernah menimpa atau menghapus isi.

    Melempar StorageError dengan pesan yang bisa ditampilkan langsung ke pengguna. Mengembalikan lokasi yang dipakai.
    """
    dd = data_dir()
    if dd is not None:
        _cek_volume_railway(dd)
        _pastikan_bisa_ditulis(dd)
        _pastikan_bisa_ditulis(uploads_dir())
    _pastikan_bisa_ditulis(db_path().parent)
    _pastikan_bisa_ditulis(custom_models_dir())
    return {"data_dir": dd, "db": db_path(), "custom_models": custom_models_dir(), "uploads": uploads_dir()}
