"""Halaman Prediction end-to-end: pilihan model berasal dari riwayat run, dan hasil memang dihitung oleh model run terpilih."""
import hashlib

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from backend.app.services.prediction_service import PredictionService
from conftest import ROOT

HALAMAN = str(ROOT / "pages" / "4_Prediction.py")


def _prediksi(at: AppTest, r: float, f: float, m: float) -> AppTest:
    at.number_input[0].set_value(r)
    at.number_input[1].set_value(f)
    at.number_input[2].set_value(m)
    at.button[0].click()
    return at.run()


def _teks(at: AppTest) -> str:
    return " ".join([*(m.value for m in at.markdown), *(c.value for c in at.caption)])


def _cluster_tampil(at: AppTest) -> int:
    return int(next(m for m in at.metric if m.label == "Cluster").value)


@pytest.fixture()
def halaman(lingkungan, buat_run_custom):
    custom = buat_run_custom(k=3, seed=1, nama="Model Toko Baru")
    at = AppTest.from_file(HALAMAN, default_timeout=60).run()
    assert not at.exception, at.exception
    return at, custom


def test_pilihan_model_berasal_dari_riwayat_run(halaman):
    at, custom = halaman
    sb = at.selectbox(key="pred_run_id")
    assert sb.options == [f"Run {custom.run_id}: Model Toko Baru (model custom)",
                          "Run 1: Model terlatih: Online Retail (hasil notebook) (model terlatih)"]
    assert sb.value == custom.run_id                       # default mengikuti run aktif (terbaru)
    teks = _teks(at)
    assert f"Run {custom.run_id}: Model Toko Baru" in teks and "Model custom" in teks


def test_hasil_prediksi_dari_model_custom_bukan_terlatih(halaman):
    at, custom = halaman
    titik = (400, 1, 90.0)
    at = _prediksi(at, *titik)
    assert not at.exception, at.exception
    ok = int(custom.model.predict(np.array([titik], float))[0])
    assert _cluster_tampil(at) == ok
    teks = _teks(at)
    assert f"Dihitung oleh Run {custom.run_id}: Model Toko Baru (model custom" in teks
    assert custom.label[ok] in teks


def test_ganti_ke_model_terlatih_lalu_kembali_ke_custom(halaman):
    at, custom = halaman
    bawaan = PredictionService()
    titik = (5, 30, 20000.0)

    at.selectbox(key="pred_run_id").select(1).run()
    assert not at.exception, at.exception
    at = _prediksi(at, *titik)
    ok_bawaan = int(bawaan.model.predict(np.array([titik], float))[0])
    assert _cluster_tampil(at) == ok_bawaan
    assert "Dihitung oleh Run 1:" in _teks(at) and "model terlatih" in _teks(at)
    assert bawaan.label[ok_bawaan] in _teks(at)

    at.selectbox(key="pred_run_id").select(custom.run_id).run()
    at = _prediksi(at, *titik)
    ok_custom = int(custom.model.predict(np.array([titik], float))[0])
    assert _cluster_tampil(at) == ok_custom
    assert f"Dihitung oleh Run {custom.run_id}:" in _teks(at)


def test_artifact_custom_hilang_menampilkan_error_jelas_tanpa_crash(lingkungan, buat_run_custom):
    custom = buat_run_custom(k=3, seed=1, nama="Model Toko Baru")
    custom.pkl.unlink()
    at = AppTest.from_file(HALAMAN, default_timeout=60).run()
    assert not at.exception, at.exception                       # tidak ada traceback ke pengguna
    teks = _teks(at)
    assert "Model run ini tidak bisa dipakai" in teks and "tidak ditemukan" in teks
    assert not at.get("form_submit_button") and not at.metric   # tidak diam-diam memakai model lain

    at.selectbox(key="pred_run_id").select(1).run()             # run terlatih tetap bisa dipilih
    assert not at.exception, at.exception
    assert "Model run ini tidak bisa dipakai" not in _teks(at)
    assert at.number_input


def test_artifact_diganti_setelah_dimuat_tidak_dilayani_dari_cache(lingkungan, buat_run_custom):
    custom = buat_run_custom(k=3, seed=1)
    at = AppTest.from_file(HALAMAN, default_timeout=60).run()
    assert not at.exception and at.number_input
    custom.pkl.write_bytes(custom.pkl.read_bytes() + b"x")      # file berubah setelah model sempat tercache
    at.run()
    assert "tidak bisa dipakai" in _teks(at) and "Hash model" in _teks(at)


def test_tanpa_run_memakai_model_terlatih_bawaan(tmp_path, monkeypatch):
    """Perilaku lama dipertahankan: database kosong dan tanpa data awal, model bawaan tetap bisa dipakai."""
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("CUSTOMERIQ_DB", str(tmp_path / "kosong.db"))
    from components import database
    monkeypatch.setattr(database, "CSV_BASELINE", tmp_path / "tidak_ada.csv")   # tidak ada data awal
    at = AppTest.from_file(HALAMAN, default_timeout=60).run()
    assert not at.exception, at.exception
    assert not [x for x in at.selectbox if x.key == "pred_run_id"]     # tanpa run tidak ada pemilih model
    at = _prediksi(at, 5, 12, 5000.0)
    assert not at.exception, at.exception
    assert "Model terlatih bawaan" in _teks(at)
