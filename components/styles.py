"""Identitas visual CustomerIQ: palet warna, warna segmen, dan CSS global.

Semua halaman memakai konstanta di sini supaya tampilannya konsisten.
"""
from __future__ import annotations

from typing import Iterable

# --- Palet utama ---------------------------------------------------------
UNGU = "#7950E8"
UNGU_TUA = "#5540A8"
UNGU_MUDA = "#B49BFF"
UNGU_PUDAR = "#EDE8FC"
LATAR = "#F5F6FA"
KARTU = "#FFFFFF"
TEKS = "#252536"
TEKS_REDUP = "#6B6F85"
GARIS = "#E7E8F0"
HIJAU = "#1E9E5A"
ORANYE = "#E8830C"
MERAH = "#D93A3A"
FONT = "'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"

# Segmen yang dikenal dari model terlatih. Abu-abu dipakai untuk "Tidak aktif"
# supaya terbaca sebagai kelompok yang pasif tanpa menambah warna di luar palet ungu.
WARNA_SEGMEN_TETAP = {
    "VIP": "#4B35A0",
    "Setia": "#7950E8",
    "Pemula aktif": "#B49BFF",
    "Tidak aktif": "#9AA0B4",
}
WARNA_CADANGAN = ["#6E5AA8", "#C9B8FF", "#8C7FBF", "#D4D7E3", "#A58BF2", "#5B6078", "#E3DBFF", "#7C8199"]


def warna_segmen(nama: Iterable[str]) -> dict[str, str]:
    """Peta nama segmen -> warna. Nama yang tidak dikenal (model custom) dapat warna cadangan."""
    peta, cadangan = {}, iter(WARNA_CADANGAN * 3)
    for n in nama:
        peta[n] = WARNA_SEGMEN_TETAP.get(n) or next(cadangan)
    return peta


def teks_di_atas(warna_hex: str) -> str:
    """Warna teks (putih atau gelap) yang terbaca di atas latar warna_hex."""
    h = warna_hex.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#FFFFFF" if (0.299 * r + 0.587 * g + 0.114 * b) < 160 else TEKS


def css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Font merek. Ikon Material Symbols dikecualikan: kalau font ikon ikut tertimpa, nama ikon
   ("hub", "person_search", ...) tampil sebagai teks dan menumpuk di menu. */
html, body, .stApp, [class*="st-"]:not([data-testid="stIconMaterial"]), button, input, textarea {{ font-family: {FONT}; }}
.stApp {{ background: {LATAR}; color: {TEKS}; }}
[data-testid="stElementContainer"]:has(> style), [data-testid="stElementContainer"]:has(style) {{ display: none; }}

/* Kerangka halaman */
[data-testid="stHeader"] {{ background: {KARTU}; border-bottom: 1px solid {GARIS}; }}
.block-container {{ padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1500px; }}
@media (max-width: 640px) {{ .block-container {{ padding: 4rem 1rem 2rem 1rem; }} }}
[data-testid="stSidebar"] {{ background: {KARTU}; border-right: 1px solid {GARIS}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

/* Menu navigasi di sidebar: merek di atas menu, menu aktif berwarna ungu */
[data-testid="stSidebarNav"]::before {{ content: "CustomerIQ"; display: block; padding: .2rem .75rem .5rem .75rem; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.01em; color: {UNGU}; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 10px; font-weight: 600; color: {TEKS}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {UNGU_PUDAR}; color: {UNGU_TUA}; font-weight: 700; }}
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: {UNGU}; }}

/* Judul halaman */
h1 {{ font-size: 1.7rem !important; font-weight: 800 !important; letter-spacing: -0.01em; color: {TEKS}; padding: 0 0 .15rem 0 !important; }}
h2, h3 {{ color: {TEKS}; font-weight: 700 !important; }}
h3 {{ font-size: 1.05rem !important; }}
[data-testid="stCaptionContainer"] {{ color: {TEKS_REDUP}; }}

/* Kartu putih (container ber-key "ciqcard_*") */
[class*="st-key-ciqcard_"] {{
  background: {KARTU}; border: 1px solid {GARIS}; border-radius: 14px;
  padding: 1rem 1.15rem 1.05rem 1.15rem; box-shadow: 0 1px 2px rgba(37,37,54,.04);
  gap: .35rem;
}}
.ciq-card-title {{ font-weight: 700; font-size: 1rem; color: {TEKS}; margin: 0; line-height: 1.3; }}
.ciq-card-note {{ font-size: .8rem; color: {TEKS_REDUP}; margin: .1rem 0 0 0; line-height: 1.4; }}

/* Kartu KPI: label dan keterangan selebar kartu; angka di kiri, sparkline kecil sejajar di kanan angka.
   Sparkline disembunyikan hanya bila kartu benar-benar sempit. */
.ciq-kpi {{
  container-type: inline-size;
  background: {KARTU}; border: 1px solid {GARIS}; border-radius: 14px; padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(37,37,54,.04); min-height: 118px; box-sizing: border-box;
}}
.ciq-kpi .lbl {{ font-weight: 600; font-size: .88rem; color: {TEKS}; line-height: 1.3; }}
.ciq-kpi .baris {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 8px; margin-top: 4px; }}
.ciq-kpi .val {{ min-width: 0; font-size: clamp(1.35rem, 9cqi, 1.8rem); font-weight: 800; color: {UNGU}; line-height: 1.15; letter-spacing: -0.01em; overflow-wrap: anywhere; }}
.ciq-kpi .val.kecil {{ font-size: clamp(1.1rem, 6.5cqi, 1.4rem); }}
.ciq-kpi .sub {{ font-size: .76rem; color: {TEKS_REDUP}; margin-top: 6px; line-height: 1.35; }}
.ciq-kpi svg {{ flex: 0 0 auto; width: 64px; height: 30px; }}
@container (max-width: 150px) {{ .ciq-kpi svg {{ display: none; }} }}

/* Streamlit memberi margin-bottom -16px pada tiap blok markdown (untuk mengimbangi margin paragraf).
   Blok HTML kita bukan paragraf, jadi margin itu membuatnya menimpa elemen di bawahnya. */
[data-testid="stMarkdownContainer"]:has(> .ciq-kpi, > .ciq-insights, > .ciq-rfm, > .ciq-kosong, > .ciq-card-title) {{ margin-bottom: 0; }}

/* Baris kartu: kartu dalam satu baris sama tinggi */
[class*="st-key-ciqrow_"] [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[class*="st-key-ciqrow_"] [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"],
[class*="st-key-ciqrow_"] [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [class*="st-key-ciqcard_"] {{ height: 100%; }}
/* Isi kartu tidak boleh ikut menyusut (teks tidak saling menimpa) */
[class*="st-key-ciqcard_"] [data-testid="stElementContainer"] {{ flex-shrink: 0; }}

/* Tablet: KPI jadi 2 kolom; baris 3 Overview: dua kartu kecil berdampingan, tren selebar layar */
@media (min-width: 641px) and (max-width: 1100px) {{
  .st-key-ciqrow_komposisi [data-testid="stColumn"] {{ flex: 1 1 100% !important; min-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(.ciq-kpi) > [data-testid="stColumn"] {{ flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important; }}
  .st-key-ciqrow_tren [data-testid="stColumn"]:nth-child(-n+2) {{ flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important; }}
  .st-key-ciqrow_tren [data-testid="stColumn"]:nth-child(3) {{ flex: 1 1 100% !important; min-width: 100% !important; }}
}}

/* Label segmen */
.ciq-pill {{ display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .82rem; font-weight: 700; line-height: 1.4; }}

/* Insight, rekomendasi, dan keadaan kosong */
.ciq-insights {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 12px; margin-top: .4rem; }}
@media (max-width: 1100px) {{ .ciq-insights {{ grid-template-columns: 1fr; }} }}
.ciq-insights .ciq-insight {{ margin: 0; }}
.ciq-insight {{ background: {KARTU}; border: 1px solid {GARIS}; border-left: 4px solid {UNGU}; border-radius: 10px; padding: 11px 15px; margin: 0 0 8px 0; font-size: .92rem; line-height: 1.5; }}
.ciq-insight.peringatan {{ border-left-color: {ORANYE}; }}
.ciq-rek {{ background: {UNGU_PUDAR}; border-radius: 10px; padding: 10px 14px; font-size: .9rem; line-height: 1.5; margin-top: .4rem; }}
.ciq-rek ul {{ margin: .25rem 0 0 0; padding-left: 1.1rem; }}
.ciq-aturan {{ font-size: .78rem; color: {TEKS_REDUP}; margin-top: .45rem; line-height: 1.4; }}
.ciq-kosong {{ background: {KARTU}; border: 1.5px dashed #CFC6EE; border-radius: 14px; padding: 2rem 1.5rem; text-align: center; color: {TEKS_REDUP}; }}
.ciq-kosong b {{ display: block; color: {TEKS}; font-size: 1.05rem; margin-bottom: .3rem; }}

/* Ringkasan RFM */
.ciq-rfm {{ display: flex; justify-content: space-between; align-items: baseline; padding: .55rem 0; border-bottom: 1px solid {GARIS}; }}
.ciq-rfm:last-child {{ border-bottom: 0; }}
.ciq-rfm .n {{ font-weight: 600; }}
.ciq-rfm .s {{ font-size: .76rem; color: {TEKS_REDUP}; }}
.ciq-rfm .v {{ font-size: 1.25rem; font-weight: 800; color: {UNGU}; text-align: right; white-space: nowrap; padding-left: .6rem; }}

/* Statistik kecil di kartu segmen */
.ciq-stat {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin: .5rem 0 .2rem 0; }}
.ciq-stat div {{ background: {LATAR}; border-radius: 8px; padding: 7px 8px; }}
.ciq-stat .k {{ font-size: .7rem; color: {TEKS_REDUP}; }}
.ciq-stat .v {{ font-size: .95rem; font-weight: 700; color: {TEKS}; }}
@media (max-width: 900px) {{ .ciq-stat {{ grid-template-columns: repeat(2, 1fr); }} }}

/* Tombol dan input */
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {{ background: {UNGU}; border-color: {UNGU}; font-weight: 600; border-radius: 10px; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {{ background: {UNGU_TUA}; border-color: {UNGU_TUA}; }}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{ border-radius: 10px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {GARIS}; border-radius: 10px; overflow: hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background: {KARTU}; border: 1.5px dashed #CFC6EE; border-radius: 12px; }}
[data-testid="stExpander"] {{ background: {KARTU}; border: 1px solid {GARIS}; border-radius: 12px; }}
</style>
"""
