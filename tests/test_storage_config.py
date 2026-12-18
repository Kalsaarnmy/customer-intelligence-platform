"""Konfigurasi penyimpanan: path lokal vs produksi (CUSTOMERIQ_DATA_DIR), pembuatan folder, lokasi database,
lokasi artifact model custom, dan model terlatih bawaan yang tetap dibaca dari repositori."""
import hashlib
import json
import platform
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from streamlit.testing.v1 import AppTest

from backend.app.services.prediction_service import ArtifactTidakValid, PredictionService
from components import config, database, model_run, pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def volume(tmp_path, monkeypatch):
    """Meniru volume Railway: CUSTOMERIQ_DATA_DIR menunjuk folder kosong, tanpa pengganti khusus."""
    v = tmp_path / "volume"
    monkeypatch.setenv(config.ENV_DATA_DIR, str(v))
    return v


# ----------------------------------------------------------------------------
# Path
# ----------------------------------------------------------------------------
def test_lokal_tanpa_data_dir_memakai_tata_letak_lama(monkeypatch):
    monkeypatch.delenv(config.ENV_DATA_DIR)
    assert config.data_dir() is None
    assert config.db_path() == ROOT / "database" / "customeriq.db"
    assert config.custom_root() == ROOT
    assert config.custom_models_dir() == ROOT / "models" / "custom"
    assert config.bundled_root() == ROOT
    assert config.uploads_dir() is None


def test_data_dir_kosong_atau_spasi_dianggap_tidak_diatur(monkeypatch):
    monkeypatch.setenv(config.ENV_DATA_DIR, "   ")
    assert config.data_dir() is None
    assert config.db_path() == ROOT / "database" / "customeriq.db"


def test_produksi_dengan_data_dir(volume):
    assert config.db_path() == volume.resolve() / "customeriq.db"
    assert config.custom_root() == volume.resolve()
    assert config.custom_models_dir() == volume.resolve() / "models" / "custom"
    assert config.uploads_dir() == volume.resolve() / "uploads"
    assert config.bundled_root() == ROOT           # model bawaan tidak pindah ke volume


def test_pengganti_khusus_menang_atas_data_dir(volume, tmp_path, monkeypatch):
    monkeypatch.setenv(config.ENV_DB, str(tmp_path / "lain.db"))
    monkeypatch.setenv(config.ENV_MODEL_ROOT, str(tmp_path / "akar"))
    assert config.db_path() == tmp_path / "lain.db"
    assert config.custom_root() == config.bundled_root() == tmp_path / "akar"


def test_database_dan_artifact_memakai_folder_yang_sama_dengan_config(volume):
    assert database.jalur_db() == config.db_path()
    assert model_run.akar_model() == config.custom_root()
    assert model_run.akar_bawaan() == config.bundled_root()


# ----------------------------------------------------------------------------
# Pembuatan folder
# ----------------------------------------------------------------------------
def test_ensure_storage_membuat_semua_folder(volume):
    assert not volume.exists()
    info = config.ensure_storage()
    for sub in ("", "models/custom", "uploads"):
        assert (volume / sub).is_dir()
    assert info["db"] == volume.resolve() / "customeriq.db"
    assert not list(volume.rglob(".tulis_*")), "file probe tidak boleh tertinggal"


def test_ensure_storage_tidak_menimpa_atau_menghapus(volume):
    config.ensure_storage()
    db = volume / "customeriq.db"
    pkl = volume / "models" / "custom" / "model_custom_a.pkl"
    db.write_bytes(b"isi-db")
    pkl.write_bytes(b"isi-model")
    config.ensure_storage()
    config.ensure_storage()
    assert db.read_bytes() == b"isi-db" and pkl.read_bytes() == b"isi-model"


def test_ensure_storage_gagal_jelas_bila_tidak_bisa_dibuat(tmp_path, monkeypatch):
    berkas = tmp_path / "bukan_folder"
    berkas.write_text("x")
    monkeypatch.setenv(config.ENV_DATA_DIR, str(berkas / "data"))
    with pytest.raises(config.StorageError, match="tidak bisa dipakai"):
        config.ensure_storage()


# ----------------------------------------------------------------------------
# Railway: volume harus terpasang dan dipakai
# ----------------------------------------------------------------------------
def test_railway_tanpa_volume_ditolak(volume, monkeypatch):
    monkeypatch.setenv("RAILWAY_SERVICE_ID", "svc")
    with pytest.raises(config.StorageError, match="tidak punya volume"):
        config.ensure_storage()
    assert not volume.exists(), "tidak boleh membuat folder data di filesystem sementara"


def test_railway_data_dir_di_luar_volume_ditolak(volume, tmp_path, monkeypatch):
    monkeypatch.setenv("RAILWAY_SERVICE_ID", "svc")
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(tmp_path / "volume_lain"))
    with pytest.raises(config.StorageError, match="di luar volume"):
        config.ensure_storage()


@pytest.mark.parametrize("sub", ["", "customeriq"])
def test_railway_data_dir_di_dalam_volume_diterima(tmp_path, monkeypatch, sub):
    mount = tmp_path / "mnt"
    mount.mkdir()
    monkeypatch.setenv("RAILWAY_SERVICE_ID", "svc")
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(mount))
    monkeypatch.setenv(config.ENV_DATA_DIR, str(mount / sub) if sub else str(mount))
    assert config.ensure_storage()["db"].parent.is_relative_to(mount.resolve())


def test_di_luar_railway_data_dir_bebas(volume):
    config.ensure_storage()          # tanpa RAILWAY_*: tidak ada pemeriksaan volume


# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
def test_database_ditulis_ke_data_dir_dan_bertahan_antar_proses(volume):
    config.ensure_storage()
    assert database.siapkan_data_awal()
    assert (volume / "customeriq.db").is_file()
    assert database.jalur_db() == volume.resolve() / "customeriq.db"
    n = len(database.daftar_run())
    # "restart": tidak ada state di memori yang dipakai ulang, hanya file di volume
    assert database.siapkan_data_awal()
    assert len(database.daftar_run()) == n == 1
    assert database.ambil_run(1)["mode"] == "pretrained"


def test_data_awal_tidak_terisi_dua_kali_oleh_sesi_serentak(volume):
    config.ensure_storage()
    hasil, galat = [], []

    def kerja():
        try:
            hasil.append(database.siapkan_data_awal())
        except Exception as e:      # pragma: no cover
            galat.append(e)
    th = [threading.Thread(target=kerja) for _ in range(8)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not galat and all(hasil)
    assert len(database.daftar_run()) == 1


# ----------------------------------------------------------------------------
# Model: terlatih dari repositori, custom dari volume
# ----------------------------------------------------------------------------
def _simpan_run_custom(k=3):
    """Simpan artifact dan run custom lewat config, sama seperti pages/5_Data_Upload.py."""
    dasar = database.muat_pelanggan(1).sample(400, random_state=3)
    rfm = dasar[["CustomerID", "Recency", "Frequency", "Monetary"]].reset_index(drop=True)
    rfm["Monetary"] = rfm["Monetary"] * 1.7 + 5
    model, out, usulan, evalk = pipeline.latih_custom(rfm, k)
    seg = out.assign(Segmen=out["Cluster"].map(usulan))
    pkl = config.custom_models_dir() / "model_custom_uji.pkl"
    pkl.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, pkl)
    label = {str(c): v for c, v in usulan.items()}
    pkl.with_suffix(".json").write_text(json.dumps({
        "nama_model": "uji", "fitur": pipeline.FITUR, "n_clusters": k, "label_cluster": label,
        "sha256_model": hashlib.sha256(pkl.read_bytes()).hexdigest(),
        "versi_library": {"python": platform.python_version(), "scikit-learn": sklearn.__version__}}), encoding="utf-8")
    rid = database.simpan_run({
        "nama": "Custom uji", "mode": "custom", "sumber": "uji", "model_versi": "custom-uji",
        "model_path": str(pkl.relative_to(config.custom_root())), "label": label,
        "silhouette": 0.3, "evaluasi": {}}, seg)
    return rid, pkl, model, seg


def test_model_custom_disimpan_dan_dimuat_dari_volume(volume):
    config.ensure_storage()
    database.siapkan_data_awal()
    rid, pkl, model, seg = _simpan_run_custom()
    assert pkl.is_relative_to(volume.resolve())
    assert database.ambil_run(rid)["model_path"] == "models/custom/model_custom_uji.pkl"   # path relatif, skema tetap

    mr = model_run.muat_model_run(rid)
    assert mr.svc.model_path == pkl.resolve()
    x = seg[pipeline.FITUR].to_numpy(float)
    assert (mr.svc.model.predict(x) == model.predict(x)).all()
    assert model_run.jejak_artifact(rid)[2] is not None


def test_model_terlatih_bawaan_tetap_dari_repositori(volume):
    config.ensure_storage()
    database.siapkan_data_awal()
    mr = model_run.muat_model_run(1)
    assert mr.svc.model_path == (ROOT / "models" / "model_kmeans.pkl").resolve()
    assert not list((volume / "models").glob("model_kmeans*")), "model bawaan tidak boleh disalin ke volume"
    # fungsi prediksi yang sudah ada tetap sama
    hasil = PredictionService().predict_one(5, 20, 5000)
    assert hasil["segmen"] == mr.svc.predict_one(5, 20, 5000)["segmen"]


def test_artifact_custom_hilang_di_volume_ditolak_bukan_diganti_model_lain(volume):
    config.ensure_storage()
    database.siapkan_data_awal()
    rid, pkl, *_ = _simpan_run_custom()
    pkl.unlink()
    with pytest.raises(ArtifactTidakValid, match="tidak ditemukan"):
        model_run.muat_model_run(rid)
    assert model_run.jejak_artifact(rid)[2] is None


def test_custom_tidak_boleh_menunjuk_model_bawaan_di_repositori(volume):
    config.ensure_storage()
    database.siapkan_data_awal()
    rid, *_ = _simpan_run_custom()
    with database.koneksi() as con:
        con.execute("UPDATE segmentation_runs SET model_path = ? WHERE run_id = ?", ("models/model_kmeans.pkl", rid))
    with pytest.raises(ArtifactTidakValid):
        model_run.muat_model_run(rid)


def test_dari_run_tanpa_root_bawaan_berperilaku_seperti_dulu(tmp_path):
    import shutil
    (tmp_path / "models").mkdir()
    for n in ("model_kmeans.pkl", "model_metadata.json"):
        shutil.copy(ROOT / "models" / n, tmp_path / "models" / n)
    run = {"run_id": 1, "mode": "pretrained", "model_path": "models/model_kmeans.pkl", "label": {}}
    assert PredictionService.dari_run(run, root=tmp_path).model_path == (tmp_path / "models" / "model_kmeans.pkl").resolve()


# ----------------------------------------------------------------------------
# Halaman (aplikasi sungguhan)
# ----------------------------------------------------------------------------
def test_app_berjalan_dan_menyiapkan_volume(volume):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Overview"
    assert (volume / "customeriq.db").is_file() and (volume / "models" / "custom").is_dir() and (volume / "uploads").is_dir()


def test_app_menampilkan_pesan_bukan_traceback_bila_penyimpanan_rusak(tmp_path, monkeypatch):
    berkas = tmp_path / "bukan_folder"
    berkas.write_text("x")
    monkeypatch.setenv(config.ENV_DATA_DIR, str(berkas / "data"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert any("Penyimpanan belum siap" in e.value for e in at.error)
    assert len(at.title) == 0      # halaman tidak dijalankan di atas penyimpanan yang rusak


def _csv_transaksi(n_pelanggan=400, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    baris, inv = [], 10000
    for c in range(12000, 12000 + n_pelanggan):
        for _ in range(int(rng.integers(1, 9))):
            inv += 1
            tgl = pd.Timestamp("2011-01-01") + pd.Timedelta(days=int(rng.integers(0, 330)), hours=int(rng.integers(8, 18)))
            for _ in range(int(rng.integers(1, 4))):
                baris.append((str(inv), str(int(rng.integers(10000, 99999))), int(rng.integers(1, 12)),
                              tgl.strftime("%Y-%m-%d %H:%M:%S"), round(float(rng.uniform(0.5, 30)), 2), c, "United Kingdom"))
    return pd.DataFrame(baris, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice",
                                        "CustomerID", "Country"]).to_csv(index=False).encode()


def _simpan_lewat_halaman(at: AppTest) -> AppTest:
    # Pilih radio lewat label: radio "Sumber data" hanya ada bila data/Online_Retail.csv ada (tidak ada di produksi/CI).
    [r for r in at.radio if r.label == "Mode segmentasi"][0].set_value("Latih model custom").run()
    [b for b in at.button if b.label == "Proses dataset"][0].click().run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    return at


def test_tombol_simpan_halaman_data_upload_menulis_ke_volume_dan_tidak_menimpa(volume):
    """Jalur simpan sungguhan di pages/5_Data_Upload.py: unggah CSV, latih model custom, simpan."""
    config.ensure_storage()
    at = AppTest.from_file(str(ROOT / "pages" / "5_Data_Upload.py"), default_timeout=120).run()
    at.file_uploader[0].upload("sintetis.csv", _csv_transaksi(), "text/csv").run()
    _simpan_lewat_halaman(at)

    # Isi folder dengan artifact lama bernama sama dengan detik-detik berikut, supaya tabrakan nama pasti terjadi.
    from datetime import datetime, timedelta
    lama = {}
    for d in range(-1, 6):
        cap = (datetime.now() + timedelta(seconds=d)).strftime("%Y%m%d_%H%M%S")
        f = config.custom_models_dir() / f"model_custom_{cap}.pkl"
        f.write_bytes(b"artifact-lama-" + cap.encode())
        lama[f] = f.read_bytes()

    [b for b in at.button if b.label.startswith("Simpan hasil")][0].click().run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])

    assert all(f.read_bytes() == isi for f, isi in lama.items()), "artifact yang sudah ada tertimpa"
    baru = [f for f in config.custom_models_dir().glob("model_custom_*.pkl") if f not in lama]
    assert len(baru) == 1 and baru[0].with_suffix(".json").is_file()
    assert "_2" in baru[0].stem, "tabrakan nama harus diselesaikan dengan akhiran, bukan menimpa"

    run = database.ambil_run(int(database.daftar_run()["run_id"].max()))
    assert run["mode"] == "custom" and run["model_path"] == f"models/custom/{baru[0].name}"
    mr = model_run.muat_model_run(run["run_id"])
    assert mr.svc.model_path == baru[0].resolve()
    assert (volume / "customeriq.db").is_file()
