"""Export CSV: kolom, kesesuaian angka dengan tabel dashboard, dan kepatuhan pada filter, pencarian, serta urutan."""
import io

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from components import database, export, pipeline
from conftest import ROOT

KOLOM = ["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Segmen"]
HALAMAN_ANALISIS = str(ROOT / "pages" / "3_Customer_Analysis.py")
HALAMAN_SEGMEN = str(ROOT / "pages" / "2_Segmentation.py")


def _baca(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


@pytest.fixture()
def df_run(lingkungan) -> pd.DataFrame:
    return database.muat_pelanggan(1)


@pytest.fixture()
def rekam_csv(monkeypatch):
    """Menangkap tabel dan byte yang benar-benar dikirim halaman ke st.download_button."""
    asli = export.csv_pelanggan
    hasil = {}

    def _spy(tabel):
        data = asli(tabel)
        hasil.update(tabel=tabel.copy(), data=data)
        return data
    monkeypatch.setattr(export, "csv_pelanggan", _spy)
    return hasil


# ---------------------------------------------------------------- 1. kolom yang benar
def test_csv_memuat_kolom_yang_diminta_dengan_urutan_tetap(df_run):
    d = _baca(export.csv_pelanggan(df_run))
    assert list(d.columns) == KOLOM
    assert len(d) == len(df_run)
    assert d["CustomerID"].is_unique


def test_csv_tidak_membawa_kolom_lain_walau_tabel_punya_banyak_kolom(df_run):
    tabel = df_run.assign(TotalQty=1, AvgBasket=2, Ekstra="x")
    assert list(_baca(export.csv_pelanggan(tabel)).columns) == KOLOM


def test_angka_csv_sama_dengan_tabel_dashboard(df_run):
    d = _baca(export.csv_pelanggan(df_run))
    asal = df_run.reset_index(drop=True)
    assert (d["CustomerID"] == asal["CustomerID"]).all()
    assert (d["Recency"] == asal["Recency"]).all() and (d["Frequency"] == asal["Frequency"]).all()
    assert (d["Cluster"] == asal["Cluster"]).all() and (d["Segmen"] == asal["Segmen"]).all()
    assert (d["Monetary"] == asal["Monetary"].round(2)).all()           # dashboard menampilkan Monetary dua desimal


def test_monetary_ditulis_dua_desimal(df_run):
    baris = export.csv_pelanggan(df_run.head(1).assign(Monetary=1500.5)).decode().splitlines()[1]
    assert baris.split(",")[3] == "1500.50"


def test_segmen_berawalan_rumus_dinetralkan(df_run):
    tabel = df_run.head(2).assign(Segmen=["=HYPERLINK(\"http://x\")", "+cmd"])
    d = _baca(export.csv_pelanggan(tabel))
    assert d["Segmen"].tolist() == ["'=HYPERLINK(\"http://x\")", "'+cmd"]


def test_ringkasan_segmen_sesuai_profil(df_run):
    profil = pipeline.profil_segmen(df_run.assign(Cluster=df_run["Cluster"]))
    d = _baca(export.csv_ringkasan_segmen(profil))
    assert d["Segmen"].tolist() == profil.index.tolist()
    assert d["Pelanggan"].tolist() == profil["Pelanggan"].tolist()
    assert d["Total Monetary"].round(2).tolist() == profil["Total"].round(2).tolist()
    assert d["%Pelanggan"].round(2).tolist() == profil["%Pelanggan"].round(2).tolist()
    assert {"Segmen", "Cluster", "Pelanggan", "Recency_med", "Frequency_med", "Monetary_med", "%Pendapatan"} <= set(d.columns)


# ---------------------------------------------------------------- 2. export mengikuti filter
def test_helper_filter_segmen_dan_cari(df_run):
    vip = export.saring_segmen(df_run, ["VIP"])
    assert set(vip["Segmen"]) == {"VIP"} and len(vip) == (df_run["Segmen"] == "VIP").sum()
    assert len(export.saring_segmen(df_run, [])) == len(df_run)
    hasil = export.cari_id(vip, "13")
    assert hasil["CustomerID"].astype(str).str.contains("13").all()
    assert len(export.cari_id(df_run, "")) == len(df_run)
    assert export.cari_id(df_run, "9999999").empty


def test_halaman_export_default_memuat_semua_pelanggan(lingkungan, rekam_csv, df_run):
    at = AppTest.from_file(HALAMAN_ANALISIS, default_timeout=60).run()
    assert not at.exception, at.exception
    tombol = at.get("download_button")
    assert len(tombol) == 1 and tombol[0].proto.label == "Download CSV" and not tombol[0].proto.disabled
    d = _baca(rekam_csv["data"])
    assert list(d.columns) == KOLOM and len(d) == len(df_run)           # seluruh pelanggan, bukan hanya halaman 25 baris


def test_halaman_export_mengikuti_filter_segmen_dan_pencarian(lingkungan, rekam_csv, df_run):
    at = AppTest.from_file(HALAMAN_ANALISIS, default_timeout=60).run()
    at.multiselect[0].select("VIP")
    at.text_input[0].set_value("13").run()
    assert not at.exception, at.exception

    d = _baca(rekam_csv["data"])
    harap = df_run[(df_run["Segmen"] == "VIP") & df_run["CustomerID"].astype(str).str.contains("13", regex=False)]
    assert 0 < len(d) < len(df_run)
    assert set(d["Segmen"]) == {"VIP"}
    assert set(d["CustomerID"]) == set(harap["CustomerID"])
    assert len(d) == len(harap)

    # tabel yang tampil di layar dan isi CSV adalah himpunan yang sama (baris pertama = halaman 1)
    tampil = at.dataframe[0].value
    n = len(tampil)
    assert tampil["CustomerID"].tolist() == d["CustomerID"].head(n).tolist()
    assert tampil["Recency"].tolist() == d["Recency"].head(n).tolist()
    assert tampil["Frequency"].tolist() == d["Frequency"].head(n).tolist()
    assert tampil["Monetary"].round(2).tolist() == d["Monetary"].head(n).tolist()
    assert tampil["Cluster"].tolist() == d["Cluster"].head(n).tolist()
    assert tampil["Segment Name"].tolist() == d["Segmen"].head(n).tolist()


def test_halaman_export_mengikuti_urutan_tabel(lingkungan, rekam_csv):
    at = AppTest.from_file(HALAMAN_ANALISIS, default_timeout=60).run()
    at.selectbox[0].select("Recency")        # Urutkan
    at.selectbox[1].select("Terkecil").run()  # Arah
    assert not at.exception, at.exception
    d = _baca(rekam_csv["data"])
    assert d["Recency"].is_monotonic_increasing
    assert at.dataframe[0].value["CustomerID"].tolist() == d["CustomerID"].head(len(at.dataframe[0].value)).tolist()


def test_halaman_tombol_nonaktif_bila_tidak_ada_hasil(lingkungan, rekam_csv):
    at = AppTest.from_file(HALAMAN_ANALISIS, default_timeout=60).run()
    at.text_input[0].set_value("99999999").run()
    assert not at.exception, at.exception
    assert at.get("download_button")[0].proto.disabled
    assert len(_baca(rekam_csv["data"])) == 0


def test_halaman_export_memakai_run_aktif(lingkungan, buat_run_custom, rekam_csv):
    c = buat_run_custom(k=3, seed=1)
    at = AppTest.from_file(HALAMAN_ANALISIS, default_timeout=60)
    at.session_state["run_id_aktif"] = c.run_id
    at.run()
    assert not at.exception, at.exception
    d = _baca(rekam_csv["data"])
    assert set(d["CustomerID"]) == set(c.seg["CustomerID"]) and len(d) == len(c.seg)
    assert set(d["Segmen"]) == set(c.seg["Segmen"])


# ---------------------------------------------------------------- ringkasan segmentasi
def test_halaman_segmentation_punya_export_ringkasan(lingkungan, monkeypatch, df_run):
    dipakai = {}
    asli = export.csv_ringkasan_segmen
    monkeypatch.setattr(export, "csv_ringkasan_segmen", lambda p: dipakai.update(profil=p.copy()) or asli(p))
    at = AppTest.from_file(HALAMAN_SEGMEN, default_timeout=60).run()
    assert not at.exception, at.exception
    assert [b.proto.label for b in at.get("download_button")] == ["Download ringkasan segmen (CSV)"]
    assert dipakai["profil"]["Pelanggan"].sum() == len(df_run)
