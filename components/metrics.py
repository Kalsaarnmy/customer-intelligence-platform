"""Kartu metrik, format angka, serta insight dan rekomendasi berbasis aturan.

Rekomendasi dihasilkan dari aturan yang membandingkan profil RFM terukur dengan median seluruh
pelanggan. Itu bukan keluaran model machine learning dan bukan prediksi hasil kampanye.
"""
from __future__ import annotations

from html import escape
from typing import Any, Sequence

import pandas as pd
import streamlit as st

from components import styles

MATA_UANG = "£"  # dataset Online Retail memakai GBP


# ----------------------------------------------------------------------------
# Format angka (gaya Indonesia: titik ribuan, koma desimal)
# ----------------------------------------------------------------------------
def angka(x: float, desimal: int = 0) -> str:
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def uang(x: float, desimal: int = 0) -> str:
    return f"{MATA_UANG}{angka(x, desimal)}"


def uang_ringkas(x: float) -> str:
    a = abs(x)
    if a >= 1e9:
        return f"{MATA_UANG}{angka(x / 1e9, 2)} M"
    if a >= 1e6:
        return f"{MATA_UANG}{angka(x / 1e6, 2)} jt"
    if a >= 1e4:
        return f"{MATA_UANG}{angka(x / 1e3, 1)} rb"
    return uang(x)


def persen(x: float, desimal: int = 1) -> str:
    return f"{angka(x, desimal)}%"


# ----------------------------------------------------------------------------
# Elemen tampilan
# ----------------------------------------------------------------------------
def _spark(nilai: Sequence[float], jenis: str, w: int = 72, h: int = 34) -> str:
    v = [float(x) for x in nilai if pd.notna(x)]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    skala = (hi - lo) or 1.0
    if jenis == "area":
        pts = [(i / (len(v) - 1) * w, h - 4 - (x - lo) / skala * (h - 12)) for i, x in enumerate(v)]
        garis = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        luas = f"0,{h} {garis} {w},{h}"
        return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
                f'<defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{styles.UNGU}" stop-opacity=".45"/>'
                f'<stop offset="1" stop-color="{styles.UNGU}" stop-opacity=".03"/></linearGradient></defs>'
                f'<polygon points="{luas}" fill="url(#sg)"/><polyline points="{garis}" fill="none" stroke="{styles.UNGU}" stroke-width="2"/></svg>')
    lebar = w / len(v)
    puncak = hi or 1.0
    batang = ""
    for i, x in enumerate(v):
        tinggi = max(4.0, x / puncak * (h - 4))
        batang += (f'<rect x="{i * lebar + lebar * .15:.1f}" y="{h - tinggi:.1f}" width="{lebar * .7:.1f}" '
                   f'height="{tinggi:.1f}" rx="2" fill="{styles.UNGU}"/>')
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">{batang}</svg>'


def kartu_kpi(label: str, nilai: str, sub: str | None = None, spark: Sequence[float] | None = None,
              jenis: str = "bar", kecil: bool = False) -> None:
    """Kartu KPI putih: label, angka besar ungu, keterangan, dan grafik mini opsional dari data."""
    kls = "val kecil" if kecil else "val"
    sub_html = f'<div class="sub">{escape(sub)}</div>' if sub else ""
    grafik = _spark(spark, jenis) if spark is not None else ""
    st.markdown(
        f'<div class="ciq-kpi"><div class="lbl">{escape(label)}</div>'
        f'<div class="baris"><div class="{kls}">{escape(nilai)}</div>{grafik}</div>{sub_html}</div>', unsafe_allow_html=True)


def pill(nama: str, warna: str) -> str:
    return f'<span class="ciq-pill" style="background:{warna};color:{styles.teks_di_atas(warna)}">{escape(nama)}</span>'


def judul_kartu(judul: str, catatan: str | None = None) -> None:
    n = f'<div class="ciq-card-note">{escape(catatan)}</div>' if catatan else ""
    st.markdown(f'<div class="ciq-card-title">{escape(judul)}</div>{n}', unsafe_allow_html=True)


def ringkasan_rfm(g: dict[str, float]) -> None:
    baris = [("Recency", "hari sejak belanja terakhir", g["R_mean"], g["R_med"], 1, " hari"),
             ("Frequency", "jumlah invoice", g["F_mean"], g["F_med"], 1, "x"),
             ("Monetary", "total belanja", g["M_mean"], g["M_med"], 0, "")]
    html = ""
    for nama, ket, mean, med, d, suf in baris:
        v = uang(mean) if nama == "Monetary" else f"{angka(mean, d)}{suf}"
        m = uang(med) if nama == "Monetary" else f"{angka(med, d)}{suf}"
        html += (f'<div class="ciq-rfm"><div><div class="n">{nama}</div><div class="s">{ket}, median {m}</div></div>'
                 f'<div class="v">{v}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


def keadaan_kosong(judul: str, isi: str) -> None:
    st.markdown(f'<div class="ciq-kosong"><b>{escape(judul)}</b>{escape(isi)}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Aturan interpretasi dan rekomendasi
# ----------------------------------------------------------------------------
def _aturan(r: float, f: float, m: float, ref: dict[str, float]) -> dict[str, Any]:
    r_t, f_t, m_t = r > ref["R_med"], f > ref["F_med"], m > ref["M_med"]
    if not r_t and f_t and m_t:
        kat = "Aktif, sering, dan bernilai besar"
        rek = ["Program loyalitas, akses awal produk baru, dan layanan prioritas.",
               "Jaga kontak rutin: kehilangan pelanggan seperti ini paling mahal."]
    elif not r_t and f_t:
        kat = "Aktif dan sering, nilai belanja relatif kecil"
        rek = ["Dorong nilai belanja lewat bundling, cross-sell, atau ambang gratis ongkir.",
               "Pertahankan kebiasaan belanja dengan penawaran berkala."]
    elif r_t and f_t:
        kat = "Dulu cukup sering belanja, sudah lama tidak kembali"
        rek = ["Kirim pengingat sebelum jarak belanja makin panjang, misalnya rekomendasi produk yang pernah dibeli.",
               "Tawarkan bundling atau upsell yang relevan. Jangan langsung memberi diskon besar."]
    elif not r_t:
        kat = "Baru belanja, frekuensi masih rendah"
        rek = ["Dorong pembelian kedua dengan voucher atau rekomendasi produk.",
               "Pantau apakah mereka kembali dalam beberapa minggu ke depan."]
    else:
        kat = "Lama tidak belanja dan jarang"
        rek = ["Kampanye win-back berbiaya rendah (email atau notifikasi).",
               "Hindari investasi pemasaran besar pada kelompok ini."]

    def arah(ya: bool) -> str:
        return "di atas" if ya else "di bawah atau sama dengan"

    aturan = (f"Aturan yang terpenuhi: Recency {angka(r, 0)} hari {arah(r_t)} median seluruh pelanggan "
              f"({angka(ref['R_med'], 0)}), Frequency {angka(f, 0)} {arah(f_t)} median ({angka(ref['F_med'], 0)}), "
              f"Monetary {uang(m)} {arah(m_t)} median ({uang(ref['M_med'])}).")
    return {"kategori": kat, "rekomendasi": rek, "aturan": aturan}


def interpretasi_segmen(baris: pd.Series, ref: dict[str, float]) -> dict[str, Any]:
    """Interpretasi dan rekomendasi satu segmen dari median RFM terukur."""
    a = _aturan(baris["Recency_med"], baris["Frequency_med"], baris["Monetary_med"], ref)
    a["interpretasi"] = (
        f"{a['kategori']}. Median: terakhir belanja {angka(baris['Recency_med'], 0)} hari lalu, "
        f"{angka(baris['Frequency_med'], 0)} invoice, belanja {uang(baris['Monetary_med'])}. "
        f"Kelompok ini {persen(baris['%Pelanggan'])} dari pelanggan dan menyumbang {persen(baris['%Pendapatan'])} pendapatan.")
    return a


def interpretasi_pelanggan(r: float, f: float, m: float, ref: dict[str, float]) -> dict[str, Any]:
    a = _aturan(r, f, m, ref)
    a["interpretasi"] = (f"{a['kategori']}. Terakhir belanja {angka(r, 0)} hari lalu, {angka(f, 0)} invoice, "
                         f"total belanja {uang(m)}.")
    return a


def tampilkan_rekomendasi(a: dict[str, Any]) -> None:
    item = "".join(f"<li>{escape(x)}</li>" for x in a["rekomendasi"])
    st.markdown(
        f'<div class="ciq-rek"><b>Strategi yang bisa dipertimbangkan</b><ul>{item}</ul></div>'
        f'<div class="ciq-aturan">Rekomendasi berbasis aturan, bukan keluaran model. Hasilnya belum tentu terwujud. '
        f'{escape(a["aturan"])}</div>', unsafe_allow_html=True)


def buat_insight(profil: pd.DataFrame, g: dict[str, float]) -> list[tuple[str, bool]]:
    """Insight singkat dari hasil analisis aktual. Tiap item: (teks, perlu_perhatian)."""
    out: list[tuple[str, bool]] = []
    top = profil["%Pendapatan"].idxmax()
    out.append((f"{top} menyumbang pendapatan terbesar: {persen(profil.loc[top, '%Pendapatan'])} dari total, "
                f"padahal hanya {persen(profil.loc[top, '%Pelanggan'])} dari pelanggan.", False))
    besar = profil["Pelanggan"].idxmax()
    if besar != top:
        out.append((f"{besar} adalah kelompok terbesar ({angka(profil.loc[besar, 'Pelanggan'])} pelanggan, "
                    f"{persen(profil.loc[besar, '%Pelanggan'])}) tetapi hanya menyumbang {persen(profil.loc[besar, '%Pendapatan'])} pendapatan.", False))
    # kandidat retensi: pernah sering belanja (Frequency median di atas median umum) tetapi lama tidak belanja
    pernah = profil[profil["Frequency_med"] > g["F_med"]]
    if len(pernah) and pernah["Recency_med"].max() > g["R_med"]:
        s = pernah["Recency_med"].idxmax()
        out.append((f"{s} layak dipantau untuk retensi: median {angka(profil.loc[s, 'Frequency_med'], 0)} invoice, tetapi terakhir belanja "
                    f"{angka(profil.loc[s, 'Recency_med'], 0)} hari lalu (median seluruh pelanggan {angka(g['R_med'], 0)} hari). "
                    f"Ini indikasi dari data historis, bukan prediksi pelanggan akan pergi.", True))
    lama = profil["Recency_med"].idxmax()
    if profil.loc[lama, "Recency_med"] > g["R_med"]:
        out.append((f"{lama} paling lama tidak belanja (median {angka(profil.loc[lama, 'Recency_med'], 0)} hari) dan hanya "
                    f"menyumbang {persen(profil.loc[lama, '%Pendapatan'])} pendapatan. Cocok untuk kampanye win-back berbiaya rendah.", True))
    return out
