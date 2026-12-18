"""Menguji lapisan data dashboard (pipeline, SQLite) dan alur halaman dengan database sementara."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from components import database, pipeline  # noqa: E402


@pytest.fixture()
def db_sementara(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOMERIQ_DB", str(tmp_path / "t.db"))
    return tmp_path / "t.db"


def _csv_kecil() -> pd.DataFrame:
    t = lambda s: pd.Timestamp(s)
    baris = [
        ("1001", "10001", 5, t("2011-01-10 10:00"), 2.0, 1, "UK"),
        ("1002", "10001", 3, t("2011-02-10 10:00"), 2.0, 1, "UK"),
        ("C1003", "10001", -3, t("2011-02-12 10:00"), 2.0, 1, "UK"),   # membatalkan 1002
        ("1004", "10002", 2, t("2011-03-01 10:00"), 4.0, 2, "UK"),
        ("1005", "POST", 1, t("2011-03-01 10:00"), 9.0, 2, "UK"),     # non-produk
        ("1006", "10003", 1, t("2011-03-02 10:00"), 3.0, np.nan, "UK"),  # tanpa ID
        ("1007", "10003", -1, t("2011-03-02 10:00"), 3.0, 2, "UK"),   # qty negatif tanpa C
    ]
    return pd.DataFrame(baris, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"])


def test_bersihkan_dan_rfm_mengikuti_aturan_notebook():
    bersih, log = pipeline.bersihkan(_csv_kecil())
    assert set(bersih["CustomerID"]) == {1, 2}
    assert len(bersih[bersih["CustomerID"] == 1]) == 1            # 1002 dibuang bersama pembatalannya
    rfm, acuan = pipeline.hitung_rfm(bersih)
    assert acuan == pd.Timestamp("2011-03-02")
    r1 = rfm.set_index("CustomerID").loc[1]
    assert (r1["Recency"], r1["Frequency"], r1["Monetary"]) == (51, 1, 10.0)


def test_kolom_hilang_terdeteksi():
    assert pipeline.kolom_hilang(pd.DataFrame({"InvoiceNo": ["1"]})) == ["StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]


def test_data_awal_cocok_dengan_model(db_sementara):
    from backend.app.services.prediction_service import PredictionService
    assert database.siapkan_data_awal()
    df = database.muat_pelanggan(1)
    svc = PredictionService()
    pred = svc.model.predict(df[pipeline.FITUR].to_numpy(float))
    assert (pred == df["Cluster"].to_numpy()).all()
    assert (df["Cluster"].map(svc.label) == df["Segmen"]).all()
    assert len(df) == svc.metadata["n_pelanggan_latih"]


def test_simpan_dan_hapus_run(db_sementara):
    database.siapkan_data_awal()
    df = database.muat_pelanggan(1).head(50)
    rid = database.simpan_run({"nama": "uji", "mode": "custom", "label": {"0": "A"}}, df)
    assert len(database.muat_pelanggan(rid)) == 50
    database.hapus_run(rid)
    assert database.muat_pelanggan(rid).empty and len(database.muat_pelanggan(1)) == 4324


def test_latih_custom_menolak_data_terlalu_kecil():
    rfm = pd.DataFrame({"CustomerID": range(10), "Recency": 1, "Frequency": 1, "Monetary": 5.0})
    with pytest.raises(ValueError):
        pipeline.latih_custom(rfm, 3)


@pytest.mark.parametrize("nama", ["1_Overview", "2_Segmentation", "3_Customer_Analysis", "4_Prediction", "5_Data_Upload"])
def test_halaman_dengan_data_awal(db_sementara, nama):
    at = AppTest.from_file(str(ROOT / "pages" / f"{nama}.py"), default_timeout=60).run()
    assert not at.exception, at.exception


def test_halaman_menampilkan_keadaan_kosong_tanpa_data(db_sementara, monkeypatch):
    monkeypatch.setattr(database, "CSV_BASELINE", ROOT / "tidak_ada.csv")
    for nama in ["1_Overview", "2_Segmentation", "3_Customer_Analysis"]:
        at = AppTest.from_file(str(ROOT / "pages" / f"{nama}.py"), default_timeout=60).run()
        assert not at.exception, at.exception
        assert any("Belum ada hasil segmentasi" in m.value for m in at.markdown)


def test_filter_pelanggan_berdasarkan_id(db_sementara):
    at = AppTest.from_file(str(ROOT / "pages" / "3_Customer_Analysis.py"), default_timeout=60).run()
    at.text_input[0].set_value("12347").run()
    assert not at.exception
    assert any("Pelanggan 12347" in m.value for m in at.markdown)


def test_prediksi_memakai_model_tersimpan(db_sementara):
    at = AppTest.from_file(str(ROOT / "pages" / "4_Prediction.py"), default_timeout=60).run()
    at.number_input[0].set_value(5)
    at.number_input[1].set_value(14)
    at.number_input[2].set_value(6447.7)
    at.button[0].click().run()
    assert not at.exception
    assert any("VIP" in m.value for m in at.markdown)           # contoh uji dari metadata: VIP
