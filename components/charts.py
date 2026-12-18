"""Grafik Plotly yang dipakai antar halaman, dengan tema ungu CustomerIQ."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from components import styles

CONFIG = {"displayModeBar": False, "responsive": True}
_SEPARATOR = ",."  # desimal koma, ribuan titik


def _dasar(fig: go.Figure, tinggi: int = 300, legenda: bool = False, margin: Mapping[str, int] | None = None) -> go.Figure:
    fig.update_layout(
        height=tinggi, separators=_SEPARATOR, showlegend=legenda,
        margin=dict(l=8, r=8, t=8, b=8, **{}) if margin is None else dict(margin),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=styles.FONT, color=styles.TEKS, size=12),
        hoverlabel=dict(bgcolor="white", bordercolor=styles.GARIS, font=dict(family=styles.FONT, color=styles.TEKS)),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="left", x=0, font=dict(size=11)),
        colorway=[styles.UNGU, styles.UNGU_TUA, styles.UNGU_MUDA, "#9AA0B4"],
    )
    # automargin: label sumbu (nama segmen, bulan, angka) tidak terpotong di tepi kartu
    fig.update_xaxes(showgrid=False, linecolor=styles.GARIS, tickfont=dict(color=styles.TEKS_REDUP), zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#ECEDF3", zeroline=False, tickfont=dict(color=styles.TEKS_REDUP), automargin=True)
    return fig


def figur_kosong(pesan: str, tinggi: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=pesan, showarrow=False, font=dict(size=13, color=styles.TEKS_REDUP), xref="paper", yref="paper", x=.5, y=.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _dasar(fig, tinggi)


# ----------------------------------------------------------------------------
# Komposisi segmen
# ----------------------------------------------------------------------------
def donat_segmen(profil: pd.DataFrame, warna: Mapping[str, str], tinggi: int = 300) -> go.Figure:
    """Donat jumlah pelanggan per segmen (label: jumlah dan persen)."""
    fig = go.Figure(go.Pie(
        labels=profil.index, values=profil["Pelanggan"], hole=.64, sort=False, direction="clockwise",
        marker=dict(colors=[warna[s] for s in profil.index], line=dict(color="white", width=2)),
        texttemplate="%{percent:.1%}", textfont=dict(size=11),
        hovertemplate="<b>%{label}</b><br>%{value:,.0f} pelanggan (%{percent:.1%})<extra></extra>"))
    fig.add_annotation(text=f"<b>{profil['Pelanggan'].sum():,.0f}</b>".replace(",", ".") + f"<br><span style='font-size:11px;color:{styles.TEKS_REDUP}'>pelanggan</span>",
                       showarrow=False, font=dict(size=20, color=styles.TEKS))
    return _dasar(fig, tinggi, legenda=True, margin=dict(l=8, r=8, t=8, b=36))


def bar_horizontal(nilai: pd.Series, warna: Mapping[str, str], teks: pd.Series | None = None, judul_x: str = "",
                   tinggi: int = 300, fmt: str = ",.0f", prefix: str = "") -> go.Figure:
    """Bar horizontal per segmen; nilai terbesar di atas."""
    nilai = nilai.sort_values(ascending=True)
    t = teks.reindex(nilai.index) if teks is not None else nilai.map(lambda v: f"{prefix}{v:,.0f}")
    fig = go.Figure(go.Bar(
        x=nilai.values, y=nilai.index, orientation="h", marker=dict(color=[warna[s] for s in nilai.index]),
        text=t.values, textposition="outside", cliponaxis=False, textfont=dict(size=11),
        hovertemplate=f"<b>%{{y}}</b><br>{prefix}%{{x:{fmt}}}<extra></extra>"))
    fig.update_xaxes(title=judul_x, showgrid=True, gridcolor="#ECEDF3", range=[0, nilai.max() * 1.4], tickformat="~s")
    fig.update_yaxes(showgrid=False, automargin=True)
    fig.update_xaxes(automargin=True)
    return _dasar(fig, tinggi, margin=dict(l=8, r=40, t=8, b=8))


def bar_jumlah(profil: pd.DataFrame, warna: Mapping[str, str], tinggi: int = 280) -> go.Figure:
    """Bar vertikal jumlah pelanggan per segmen."""
    p = profil.sort_values("Pelanggan", ascending=False)
    fig = go.Figure(go.Bar(
        x=p.index, y=p["Pelanggan"], marker=dict(color=[warna[s] for s in p.index]),
        text=p["Pelanggan"].map(lambda v: f"{v:,.0f}".replace(",", ".")), textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>%{y:,.0f} pelanggan<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, p["Pelanggan"].max() * 1.2])
    return _dasar(fig, tinggi, margin=dict(l=8, r=8, t=20, b=8))


def kontribusi_segmen(profil: pd.DataFrame, tinggi: int = 300) -> go.Figure:
    """Porsi pelanggan dibanding porsi pendapatan per segmen."""
    p = profil.sort_values("%Pendapatan", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=p.index, y=p["%Pelanggan"], name="% pelanggan", marker_color=styles.UNGU_MUDA,
                hovertemplate="<b>%{x}</b><br>%{y:.1f}% pelanggan<extra></extra>")
    fig.add_bar(x=p.index, y=p["%Pendapatan"], name="% pendapatan", marker_color=styles.UNGU_TUA,
                hovertemplate="<b>%{x}</b><br>%{y:.1f}% pendapatan<extra></extra>")
    fig.update_layout(barmode="group", bargap=.35)
    fig.update_yaxes(ticksuffix="%")
    return _dasar(fig, tinggi, legenda=True, margin=dict(l=8, r=8, t=8, b=40))


# ----------------------------------------------------------------------------
# Tren
# ----------------------------------------------------------------------------
def tren_bulanan(bulanan: pd.DataFrame, tinggi: int = 300) -> go.Figure:
    """Area pendapatan bulanan. Bulan terakhir ditandai bila datanya belum penuh."""
    tgl = pd.to_datetime(bulanan["bulan"] + "-01")
    fig = go.Figure(go.Scatter(
        x=tgl, y=bulanan["pendapatan"], mode="lines+markers", line=dict(color=styles.UNGU, width=2.5),
        marker=dict(size=7, color=styles.UNGU, line=dict(color="white", width=1.5)),
        fill="tozeroy", fillcolor="rgba(121,80,232,.12)",
        customdata=bulanan["invoice"],
        hovertemplate="<b>%{x|%b %Y}</b><br>Pendapatan £%{y:,.0f}<br>%{customdata:,.0f} invoice<extra></extra>"))
    fig.update_xaxes(tickformat="%b %Y")
    fig.update_yaxes(tickprefix="£", tickformat="~s")
    return _dasar(fig, tinggi, margin=dict(l=8, r=8, t=12, b=8))


# ----------------------------------------------------------------------------
# Segmentasi
# ----------------------------------------------------------------------------
def rfm_perbandingan(profil: pd.DataFrame, warna: Mapping[str, str], statistik: str = "mean", tinggi: int = 320) -> go.Figure:
    """Tiga panel (Recency, Frequency, Monetary), tiap panel punya skala sendiri karena nilainya jauh berbeda."""
    judul = {"Recency": "Recency (hari)", "Frequency": "Frequency (invoice)", "Monetary": "Monetary (£)"}
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(judul.values()), horizontal_spacing=.09)
    p = profil.sort_values("Total", ascending=False)
    for i, f in enumerate(judul, 1):
        v = p[f"{f}_{statistik}"]
        fig.add_bar(x=p.index, y=v, marker_color=[warna[s] for s in p.index], row=1, col=i,
                    text=v.map(lambda x: f"{x:,.0f}" if x >= 100 else f"{x:,.1f}"), textposition="outside", cliponaxis=False,
                    hovertemplate=f"<b>%{{x}}</b><br>{f}: %{{y:,.1f}}<extra></extra>")
        fig.update_yaxes(visible=False, range=[0, v.max() * 1.22], row=1, col=i)
        fig.update_xaxes(tickfont=dict(size=10), row=1, col=i)
    fig.update_annotations(font=dict(size=12, color=styles.TEKS))
    fig.update_layout(showlegend=False)
    return _dasar(fig, tinggi, margin=dict(l=8, r=8, t=30, b=8))


def scatter_cluster(df: pd.DataFrame, x: str, y: str, warna: Mapping[str, str], log: bool = True, tinggi: int = 400,
                    titik: Mapping[str, float] | None = None) -> go.Figure:
    """Sebaran pelanggan berwarna per segmen. `titik` menandai satu titik masukan (halaman Prediction)."""
    fig = go.Figure()
    for seg in [s for s in warna if s in set(df["Segmen"])]:
        d = df[df["Segmen"] == seg]
        fig.add_trace(go.Scattergl(
            x=d[x], y=d[y], mode="markers", name=seg, customdata=d[["CustomerID", "Recency", "Frequency", "Monetary"]],
            marker=dict(size=6, color=warna[seg], opacity=.7, line=dict(color="white", width=.3)),
            hovertemplate="<b>Pelanggan %{customdata[0]}</b><br>Recency %{customdata[1]:,.0f} hari<br>"
                          "Frequency %{customdata[2]:,.0f}<br>Monetary £%{customdata[3]:,.0f}<extra>" + seg + "</extra>"))
    if titik is not None:
        fig.add_trace(go.Scatter(x=[titik[x]], y=[titik[y]], mode="markers", name="Masukan Anda",
                                 marker=dict(size=17, symbol="star", color="#FFC83D", line=dict(color=styles.TEKS, width=1.5)),
                                 hovertemplate=f"<b>Masukan Anda</b><br>{x} %{{x:,.0f}}<br>{y} %{{y:,.0f}}<extra></extra>"))
    fig.update_xaxes(title=x + (" (skala log)" if log else ""), type="log" if log else "linear", showgrid=True, gridcolor="#ECEDF3")
    fig.update_yaxes(title=y + (" (skala log)" if log else ""), type="log" if log else "linear")
    return _dasar(fig, tinggi, legenda=True, margin=dict(l=8, r=8, t=8, b=50))


def elbow(evaluasi: list[dict[str, Any]], k_terpilih: int | None, tinggi: int = 280) -> go.Figure:
    """Elbow (inertia) dan silhouette untuk tiap K."""
    d = pd.DataFrame(evaluasi).sort_values("K")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Inertia (elbow)", "Silhouette"), horizontal_spacing=.12)
    for col, kolom in ((1, "inertia"), (2, "silhouette")):
        fig.add_trace(go.Scatter(x=d["K"], y=d[kolom], mode="lines+markers", line=dict(color=styles.UNGU, width=2.5),
                                 marker=dict(size=7, color=styles.UNGU), showlegend=False,
                                 hovertemplate=f"K=%{{x}}<br>{kolom} %{{y:,.3f}}<extra></extra>"), row=1, col=col)
        if k_terpilih in set(d["K"]):
            v = d.loc[d["K"] == k_terpilih, kolom].iloc[0]
            fig.add_trace(go.Scatter(x=[k_terpilih], y=[v], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(color=styles.UNGU_TUA, width=3))), row=1, col=col)
        fig.update_xaxes(title="Jumlah cluster (K)", dtick=1, row=1, col=col)
    fig.update_annotations(font=dict(size=12, color=styles.TEKS))
    return _dasar(fig, tinggi, margin=dict(l=8, r=8, t=30, b=8))


# ----------------------------------------------------------------------------
# Analisis pelanggan
# ----------------------------------------------------------------------------
def top_pelanggan(df: pd.DataFrame, warna: Mapping[str, str], n: int = 10, tinggi: int = 360) -> go.Figure:
    t = df.nlargest(n, "Monetary").sort_values("Monetary")
    fig = go.Figure(go.Bar(
        x=t["Monetary"], y=t["CustomerID"].astype(str), orientation="h", marker=dict(color=[warna[s] for s in t["Segmen"]]),
        customdata=t[["Segmen", "Frequency", "Recency"]],
        text=t["Monetary"].map(lambda v: f"£{v:,.0f}".replace(",", ".")), textposition="outside", cliponaxis=False, textfont=dict(size=11),
        hovertemplate="<b>Pelanggan %{y}</b><br>£%{x:,.0f}<br>%{customdata[0]} | %{customdata[1]:,.0f} invoice | %{customdata[2]:,.0f} hari<extra></extra>"))
    fig.update_yaxes(type="category", showgrid=False, title="ID pelanggan")
    fig.update_xaxes(showgrid=True, gridcolor="#ECEDF3", range=[0, t["Monetary"].max() * 1.25], tickformat="~s", tickprefix="£")
    return _dasar(fig, tinggi, margin=dict(l=8, r=40, t=8, b=8))


def histogram(df: pd.DataFrame, kolom: str, judul_x: str, warna: str = styles.UNGU, tinggi: int = 300,
              potong_persentil: float = 0.99, integer: bool = False) -> go.Figure:
    """Histogram dengan ekor panjang dipotong di persentil tertentu (jumlah yang dipotong dicatat di sumbu)."""
    batas = float(df[kolom].quantile(potong_persentil))
    dipotong = int((df[kolom] > batas).sum())
    d = df[df[kolom] <= batas]
    ukuran = max(1, int(np.ceil(batas / 30))) if integer else None
    fig = go.Figure(go.Histogram(
        x=d[kolom], marker=dict(color=warna, line=dict(color="white", width=1)),
        xbins=dict(size=ukuran) if ukuran else None, nbinsx=None if ukuran else 30,
        hovertemplate=f"{judul_x} %{{x}}<br>%{{y:,.0f}} pelanggan<extra></extra>"))
    fig.update_xaxes(title=judul_x + (f" (tidak termasuk {dipotong:,.0f} pelanggan di atas persentil {int(potong_persentil * 100)})".replace(",", ".") if dipotong else ""))
    fig.update_yaxes(title="Pelanggan")
    fig.update_layout(bargap=.05)
    return _dasar(fig, tinggi, margin=dict(l=8, r=8, t=8, b=8))


def persentil_pelanggan(nilai: Mapping[str, float], tinggi: int = 200) -> go.Figure:
    """Posisi satu pelanggan terhadap seluruh pelanggan (0 sampai 100, lebih tinggi = lebih baik)."""
    k = list(nilai)
    fig = go.Figure(go.Bar(x=[nilai[i] for i in k], y=k, orientation="h", marker=dict(color=styles.UNGU),
                           text=[f"{nilai[i]:.0f}" for i in k], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: lebih baik dari %{x:.0f}% pelanggan<extra></extra>"))
    fig.update_xaxes(range=[0, 112], title="Persentil (makin tinggi makin baik)", showgrid=True, gridcolor="#ECEDF3")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _dasar(fig, tinggi, margin=dict(l=8, r=16, t=8, b=8))
