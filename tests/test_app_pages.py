"""Memastikan kerangka Streamlit berjalan: semua halaman terbuka tanpa error dan navigasinya lengkap."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

JUDUL = {
    "1_Overview.py": "Overview",
    "2_Segmentation.py": "Segmentation",
    "3_Customer_Analysis.py": "Customer Analysis",
    "4_Prediction.py": "Prediction",
    "5_Data_Upload.py": "Data Upload",
}


def test_lima_halaman_tersedia():
    assert sorted(p.name for p in (ROOT / "pages").glob("*.py")) == sorted(JUDUL)


@pytest.mark.parametrize("nama", JUDUL)
def test_halaman_berjalan_sendiri(nama):
    at = AppTest.from_file(str(ROOT / "pages" / nama), default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.title[0].value == JUDUL[nama]


def test_navigasi_semua_halaman():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Overview"          # halaman default
    for nama, judul in JUDUL.items():
        at.switch_page(f"pages/{nama}").run()
        assert not at.exception, f"{nama}: {at.exception}"
        assert at.title[0].value == judul


def test_sidebar_menampilkan_status_model():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    teks = " ".join(c.value for c in at.sidebar.caption)
    assert "CustomerIQ RFM K-Means" in teks and "VIP" in teks
