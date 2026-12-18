"""Segmentation: hasil K-Means, profil tiap segmen, dan evaluasi model."""
import pandas as pd
import streamlit as st

from components import charts, export, layout, metrics, pipeline, styles

layout.siapkan_halaman()
layout.header_halaman("Segmentation", "Hasil pengelompokan K-Means berdasarkan Recency, Frequency, dan Monetary, "
                                      "lengkap dengan profil dan evaluasi tiap segmen.")
run, df = layout.data_aktif()

g = pipeline.ringkasan_global(df)
profil = pipeline.profil_segmen(df)
warna = styles.warna_segmen(profil.index)
terbesar = profil["Pelanggan"].idxmax()
pendapatan_top = profil["Total"].idxmax()

if run["mode"] == "custom":
    st.info("Run ini memakai model custom. Nama segmen adalah label manual yang diberikan saat menyimpan hasil, "
            "bukan keluaran K-Means. Tinjau ulang bila data berubah.", icon=":material/info:")

# KPI
c1, c2, c3, c4 = st.columns(4)
with c1:
    metrics.kartu_kpi("Total Clusters", str(len(profil)), f"K = {run['n_cluster']}", spark=profil["Pelanggan"].tolist())
with c2:
    metrics.kartu_kpi("Customers Segmented", metrics.angka(len(df)), f"{metrics.angka(g['transaksi'])} invoice")
with c3:
    metrics.kartu_kpi("Largest Segment", terbesar, f"{metrics.angka(profil.loc[terbesar, 'Pelanggan'])} pelanggan "
                      f"({metrics.persen(profil.loc[terbesar, '%Pelanggan'])})", kecil=True)
with c4:
    metrics.kartu_kpi("Highest Revenue Segment", pendapatan_top, f"{metrics.uang_ringkas(profil.loc[pendapatan_top, 'Total'])} "
                      f"({metrics.persen(profil.loc[pendapatan_top, '%Pendapatan'])})", kecil=True)

# Distribusi dan perbandingan RFM
a1, a2 = st.columns([1, 1.7])
with a1:
    with layout.kartu("donat"):
        metrics.judul_kartu("Customer Segment Distribution", "Jumlah pelanggan dan persentase per cluster")
        st.plotly_chart(charts.donat_segmen(profil, warna, 330), config=charts.CONFIG, theme=None)
with a2:
    with layout.kartu("rfm_banding"):
        metrics.judul_kartu("RFM Cluster Comparison", "Tiap panel punya skala sendiri karena nilai R, F, dan M berbeda jauh")
        stat = st.radio("Ukuran", ["Rata-rata", "Median"], horizontal=True, label_visibility="collapsed", key="stat_rfm")
        st.plotly_chart(charts.rfm_perbandingan(profil, warna, "mean" if stat == "Rata-rata" else "med", 300),
                        config=charts.CONFIG, theme=None)
        st.caption("Rata-rata Monetary dan Frequency ditarik naik oleh sedikit pelanggan bernilai sangat besar. Median lebih mewakili pelanggan umum.")

# Scatter dan kontribusi
b1, b2 = st.columns([1.8, 1])
with b1:
    with layout.kartu("scatter"):
        metrics.judul_kartu("Cluster Scatter Plot", "Tiap titik adalah satu pelanggan, diwarnai menurut segmen")
        s1, s2, s3 = st.columns([1, 1, 1])
        x = s1.selectbox("Sumbu X", pipeline.FITUR, index=0, key="sc_x")
        y = s2.selectbox("Sumbu Y", pipeline.FITUR, index=1, key="sc_y")
        log = s3.toggle("Skala log", value=True, help="Nilai RFM sangat miring ke kanan. Skala log membuat kelompok terbaca.")
        if x == y:
            st.warning("Pilih dua dimensi yang berbeda.")
        else:
            st.plotly_chart(charts.scatter_cluster(df, x, y, warna, log, 380), config=charts.CONFIG, theme=None)
with b2:
    with layout.kartu("kontribusi"):
        metrics.judul_kartu("Monetary Contribution by Cluster", "Total belanja per segmen")
        st.plotly_chart(charts.bar_horizontal(profil["Total"], warna, teks=profil.apply(
            lambda r: f"{metrics.uang_ringkas(r['Total'])} ({metrics.persen(r['%Pendapatan'], 0)})", axis=1), prefix="£", tinggi=380),
            config=charts.CONFIG, theme=None)

# Interpretasi tiap cluster
st.markdown("### Interpretasi dan rekomendasi per segmen")
st.caption("Interpretasi dan rekomendasi dibuat dengan aturan yang membandingkan median RFM segmen dengan median seluruh pelanggan. "
           "Nama segmen adalah label manual, bukan keluaran K-Means.")
kolom = st.columns(2)
for i, (seg, r) in enumerate(profil.iterrows()):
    a = metrics.interpretasi_segmen(r, g)
    with kolom[i % 2]:
        with layout.kartu(f"seg_{i}"):
            st.markdown(f'{metrics.pill(seg, warna[seg])} <span style="color:{styles.TEKS_REDUP};font-size:.82rem">&nbsp;cluster {int(r["Cluster"])}</span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="ciq-stat">'
                f'<div><div class="k">Pelanggan</div><div class="v">{metrics.angka(r["Pelanggan"])}</div></div>'
                f'<div><div class="k">% pelanggan</div><div class="v">{metrics.persen(r["%Pelanggan"])}</div></div>'
                f'<div><div class="k">Recency rata-rata</div><div class="v">{metrics.angka(r["Recency_mean"], 1)} hari</div></div>'
                f'<div><div class="k">Frequency rata-rata</div><div class="v">{metrics.angka(r["Frequency_mean"], 1)}x</div></div>'
                f'<div><div class="k">Monetary rata-rata</div><div class="v">{metrics.uang(r["Monetary_mean"])}</div></div>'
                '</div>', unsafe_allow_html=True)
            st.markdown(a["interpretasi"])
            metrics.tampilkan_rekomendasi(a)

with st.expander("Tabel profil lengkap per segmen"):
    tabel = profil.drop(columns=["Cluster"]).rename(columns={"Total": "Total Monetary"})
    st.dataframe(tabel, width="stretch", column_config={
        "Pelanggan": st.column_config.NumberColumn(format="%d"),
        "%Pelanggan": st.column_config.NumberColumn(format="%.1f%%"),
        "%Pendapatan": st.column_config.NumberColumn(format="%.1f%%"),
        "Total Monetary": st.column_config.NumberColumn(format="£%.0f"),
        **{c: st.column_config.NumberColumn(format="%.1f") for c in tabel.columns if c.endswith(("_mean", "_med"))}})
    st.download_button("Download ringkasan segmen (CSV)", data=export.csv_ringkasan_segmen(profil),
                       file_name=f"customeriq_run{run['run_id']}_ringkasan_segmen.csv", mime="text/csv", on_click="ignore",
                       icon=":material/download:", key="unduh_ringkasan_segmen")

# Evaluasi model
st.markdown("### Cluster Evaluation")
ev = run["evaluasi"] or {}
elbow = ev.get("elbow") or []
mt = ev.get("metrik") or {}
e1, e2 = st.columns([1.5, 1])
with e1:
    with layout.kartu("elbow"):
        metrics.judul_kartu("Elbow Method dan Silhouette per jumlah cluster",
                            "Lingkaran menandai K yang dipakai" if run["mode"] == "custom" else
                            "Hasil pelatihan model (preprocessing log1p + StandardScaler), lingkaran menandai K yang dipakai")
        if elbow:
            st.plotly_chart(charts.elbow(elbow, ev.get("k_terpilih") or run["n_cluster"], 270), config=charts.CONFIG, theme=None)
        else:
            st.plotly_chart(charts.figur_kosong("Hasil elbow tidak tersedia untuk run ini", 270), config=charts.CONFIG, theme=None)
with e2:
    with layout.kartu("metrik"):
        metrics.judul_kartu("Metrik model", "Dihitung saat model dilatih")
        if mt.get("silhouette") is not None:
            st.metric("Silhouette Score", metrics.angka(mt["silhouette"], 3), help="Rentang -1 sampai 1. Makin tinggi, anggota makin dekat ke clusternya sendiri.")
        if mt.get("davies_bouldin") is not None:
            st.metric("Davies-Bouldin", metrics.angka(mt["davies_bouldin"], 3), help="Makin rendah makin baik (cluster makin terpisah).")
        if ev.get("silhouette_data_ini") is not None:
            st.metric("Silhouette pada data ini", metrics.angka(ev["silhouette_data_ini"], 3),
                      help="Model terlatih diterapkan ke dataset ini. Menunjukkan seberapa pas pembagian segmen pada data baru.")
        if mt.get("stabilitas_ari") is not None:
            st.metric("Stabilitas (ARI)", metrics.angka(mt["stabilitas_ari"], 3), help="1 berarti hasil identik saat dilatih ulang pada sampel acak.")
        if not mt and not ev.get("silhouette_data_ini"):
            st.caption("Metrik tidak tersedia untuk run ini.")

with st.expander("Apa arti metrik ini?"):
    st.markdown(
        "- **Elbow (inertia)**: jumlah jarak kuadrat anggota ke pusat clusternya. Selalu turun saat K naik. Titik tempat penurunannya melandai "
        "menandakan tambahan cluster tidak banyak membantu. Pada data RFM kurva biasanya melandai halus, jadi elbow jarang menunjuk satu titik tegas.\n"
        "- **Silhouette**: seberapa jelas pelanggan terpisah dari cluster lain. Nilai sekitar 0,3 tergolong sedang: segmen berguna untuk memprioritaskan "
        "tindakan, tetapi pelanggan di perbatasan bisa masuk segmen sebelah.\n"
        "- **Davies-Bouldin**: makin rendah makin baik. **Stabilitas (ARI)**: seberapa konsisten pembagian saat data diacak ulang.\n"
        "- Jumlah cluster dipilih dari metrik **dan** kegunaan bisnis, bukan dari tampilan grafik saja.")
    if ev.get("catatan_k"):
        st.markdown(f"**Alasan K = {ev.get('k_terpilih') or run['n_cluster']}:** {ev['catatan_k']}")
    if elbow:
        t = pd.DataFrame(elbow).rename(columns={"cluster_terkecil_pct": "cluster terkecil (%)"})
        st.dataframe(t, hide_index=True, width="stretch")
    if run["mode"] == "pretrained" and run["n_pelanggan"] != (layout.muat_metadata() or {}).get("n_pelanggan_latih"):
        st.caption("Elbow dan metrik di atas berasal dari pelatihan model, bukan dari dataset ini. Model hanya menerapkan cluster pada data baru.")
