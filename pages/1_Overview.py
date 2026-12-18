"""Overview: ringkasan eksekutif pelanggan dan pendapatan dari run yang aktif."""
import streamlit as st

from components import charts, layout, metrics, pipeline, styles

layout.siapkan_halaman()
layout.header_halaman("Overview", "Ringkasan pelanggan, pendapatan, dan komposisi segmen dari dataset yang sedang aktif.")
run, df = layout.data_aktif()

g = pipeline.ringkasan_global(df)
profil = pipeline.profil_segmen(df)
warna = styles.warna_segmen(profil.index)
bulanan = layout.bulanan_aktif(run["run_id"])
ada_bulanan = len(bulanan) >= 2

# Baris 1: empat KPI utama sejajar (desktop 4 kolom, tablet 2x2, mobile menumpuk)
with st.container(key="ciqrow_kpi"):
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metrics.kartu_kpi("Total Customers", metrics.angka(g["pelanggan"]), f"{metrics.angka(g['transaksi'])} invoice",
                          spark=profil["Pelanggan"].tolist())
    with k2:
        metrics.kartu_kpi("Total Revenue", metrics.uang_ringkas(g["pendapatan"]),
                          f"rata-rata {metrics.uang(g['rata_belanja'])} per pelanggan",
                          spark=bulanan["pendapatan"].tolist() if ada_bulanan else profil["Total"].tolist(),
                          jenis="area" if ada_bulanan else "bar")
    with k3:
        metrics.kartu_kpi("Avg Purchase Frequency", f"{metrics.angka(g['F_mean'], 1)}x",
                          f"median {metrics.angka(g['F_med'], 0)} invoice per pelanggan", spark=profil["Frequency_mean"].tolist())
    with k4:
        metrics.kartu_kpi("Customer Segments", str(len(profil)), ", ".join(profil.index), kecil=False)

# Baris 2: komposisi pelanggan dan pendapatan per segmen
with st.container(key="ciqrow_komposisi"):
    a1, a2 = st.columns(2)
    with a1:
        with layout.kartu("donat"):
            metrics.judul_kartu("Customer Distribution by Segment", "Proporsi pelanggan di tiap segmen")
            st.plotly_chart(charts.donat_segmen(profil, warna, 300), config=charts.CONFIG, theme=None)
    with a2:
        with layout.kartu("rev_seg"):
            metrics.judul_kartu("Revenue by Customer Segment", "Total belanja (Monetary) per segmen")
            st.plotly_chart(charts.bar_horizontal(profil["Total"], warna, teks=profil.apply(
                lambda r: f"{metrics.uang_ringkas(r['Total'])} ({metrics.persen(r['%Pendapatan'])})", axis=1), prefix="£", tinggi=300),
                config=charts.CONFIG, theme=None)

# Baris 3: jumlah pelanggan, ringkasan RFM, tren bulanan
with st.container(key="ciqrow_tren"):
    b1, b2, b3 = st.columns([1.05, 1.1, 1.8])
    with b1:
        with layout.kartu("jumlah"):
            metrics.judul_kartu("Customers per Segment", "Jumlah pelanggan")
            st.plotly_chart(charts.bar_jumlah(profil, warna, 260), config=charts.CONFIG, theme=None)
    with b2:
        with layout.kartu("rfm"):
            metrics.judul_kartu("RFM Summary", "Rata-rata seluruh pelanggan")
            metrics.ringkasan_rfm(g)
    with b3:
        with layout.kartu("tren"):
            metrics.judul_kartu("Monthly Revenue Trend", "Pendapatan per bulan dari tanggal transaksi")
            if ada_bulanan:
                st.plotly_chart(charts.tren_bulanan(bulanan, 260), config=charts.CONFIG, theme=None)
                st.caption(f"Data berakhir pada {bulanan['terakhir'].iloc[-1][:10]}, sehingga bulan terakhir bisa belum penuh.")
            else:
                st.plotly_chart(charts.figur_kosong("Run ini tidak menyimpan transaksi per baris", 260), config=charts.CONFIG, theme=None)
                st.caption("Tren bulanan butuh tanggal transaksi. Proses file transaksi (misalnya Online_Retail.csv) di halaman Data Upload.")

# Baris 4: insight dari hasil aktual (teks insight tidak diubah)
with layout.kartu("insight"):
    metrics.judul_kartu("Business Insights", "Dihitung otomatis dari profil segmen pada run aktif")
    item = "".join(f'<div class="ciq-insight{" peringatan" if perhatian else ""}">{teks}</div>'
                   for teks, perhatian in metrics.buat_insight(profil, g))
    st.markdown(f'<div class="ciq-insights">{item}</div>', unsafe_allow_html=True)
    st.caption("Segmentasi menggambarkan perilaku historis, bukan prediksi churn atau pembelian berikutnya.")
