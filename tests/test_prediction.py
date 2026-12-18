import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.prediction_service import (ArtifactTidakValid, InputTidakValid,  # noqa: E402
                                              PredictionService)


@pytest.fixture(scope="module")
def svc():
    return PredictionService()


@pytest.fixture(scope="module")
def meta():
    return json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))


def test_metadata_konsisten(svc, meta):
    assert meta["fitur"] == ["Recency", "Frequency", "Monetary"]
    assert len(meta["label_cluster"]) == meta["n_clusters"]
    assert len(set(meta["label_cluster"].values())) == meta["n_clusters"]


def test_contoh_uji_sesuai_harapan(svc, meta):
    for c in meta["contoh_uji"]:
        hasil = svc.predict_one(c["Recency"], c["Frequency"], c["Monetary"])
        assert hasil["segmen"] == c["segmen_diharapkan"]


def test_format_hasil(svc):
    hasil = svc.predict_one(10, 5, 1000)
    assert set(hasil) == {"cluster", "segmen", "dekat_batas", "rasio_jarak", "peringatan", "versi_model"}
    assert isinstance(hasil["cluster"], int) and isinstance(hasil["dekat_batas"], bool)


def test_batch_sama_dengan_satuan(svc, meta):
    data = meta["contoh_uji"]
    batch = svc.predict_batch(data)
    satuan = [svc.predict_one(d["Recency"], d["Frequency"], d["Monetary"]) for d in data]
    assert batch == satuan


def test_batch_kosong(svc):
    assert svc.predict_batch([]) == []


def test_pelanggan_ekstrem_tetap_bisa_diprediksi(svc):
    hasil = svc.predict_one(1, 200, 250000)       # setara pelanggan terbesar di data latih
    assert hasil["segmen"] == "VIP"


@pytest.mark.parametrize("r,f,m", [(-1, 3, 100), (5, 0, 100), (5, 3, 0), (5, 3, -10),
                                   (float("nan"), 3, 100), (5, float("inf"), 100),
                                   ("abc", 3, 100), (None, 3, 100), (True, 3, 100)])
def test_input_tidak_valid_ditolak(svc, r, f, m):
    with pytest.raises(InputTidakValid):
        svc.predict_one(r, f, m)


def test_batch_menunjuk_baris_yang_salah(svc):
    data = [{"Recency": 5, "Frequency": 3, "Monetary": 100}, {"Recency": 5, "Frequency": 3}]
    with pytest.raises(InputTidakValid, match="Data ke-1"):
        svc.predict_batch(data)


def test_peringatan_di_luar_rentang(svc):
    assert svc.predict_one(10, 3, 100)["peringatan"] == []
    assert svc.predict_one(10, 3, 10_000_000)["peringatan"]


def test_model_rusak_ditolak(tmp_path, meta):
    rusak = tmp_path / "model_kmeans.pkl"
    rusak.write_bytes(b"bukan model")
    with pytest.raises(ArtifactTidakValid):
        PredictionService(model_path=rusak)


def test_file_tidak_ada():
    with pytest.raises(FileNotFoundError):
        PredictionService(model_path=ROOT / "models" / "tidak_ada.pkl")
