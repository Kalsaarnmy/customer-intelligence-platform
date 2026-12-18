"""Customer Analysis: penjelajah pelanggan dengan pencarian, filter, dan profil per pelanggan."""
import pandas as pd
import streamlit as st

from components import charts, database, export, layout, metrics, pipeline, styles

layout.siapkan_halaman()
layout.header_halaman("Customer Analysis", "Jelajahi perilaku tiap pelanggan: cari, saring per segmen, dan lihat profil RFM individunya.")
run, df = layout.data_aktif()

g = pipeline.ringkasan_global(df)           # median acuan selalu dari seluruh pelanggan di run ini
profil_semua = pipeline.profil_segmen(df)
warna = styles.warna_segmen(profil_semua.index)

# KPI (seluruh pelanggan di run aktif)
c1, c2, c3, c4 = st.columns(4)
with c1:
    metrics.kartu_kpi("Total Customers", metrics.angka(g["pelanggan"]), f"{len(profil_semua)} segmen")
with c2:
    metrics.kartu_kpi("Average Recency", f"{metrics.angka(g['R_mean'], 1)} hari", f"median {metrics.angka(g['R_med'], 0)} hari")
with c3:
    metrics.kartu_kpi("Average Frequency", f"{metrics.angka(g['F_mean'], 1)}x", f"median {metrics.angka(g['F_med'], 0)} invoice")
with c4:
    metrics.kartu_kpi("Average Monetary", metrics.uang(g["M_mean"]), f"median {metrics.uang(g['M_med'])}")

# Filter
st.markdown("### Customer Explorer")
f1, f2, f3, f4 = st.columns([1.2, 1.6, 1, 0.8])
cari = f1.text_input("Cari ID pelanggan", placeholder="contoh: 12347", help="Cocok sebagian: ketik beberapa digit pertama atau seluruhnya.").strip()
segmen_pilih = f2.multiselect("Segmen", list(profil_semua.index), default=[], placeholder="Semua segmen")
urut_kolom = f3.selectbox("Urutkan", ["Monetary", "Frequency", "Recency", "CustomerID"])
arah = f4.selectbox("Arah", ["Terbesar", "Terkecil"])

dis = export.saring_segmen(df, segmen_pilih)    # grafik mengikuti filter segmen
tabel = export.cari_id(dis, cari)               # tabel dan ekspor CSV memakai hasil saring yang sama
tabel = tabel.sort_values(urut_kolom, ascending=(arah == "Terkecil")).reset_index(drop=True)

# Halaman tabel
ukuran = 25
n = len(tabel)
n_hal = max(1, -(-n // ukuran))
h1, h2, h3 = st.columns([2.6, 1, 1.1], vertical_alignment="bottom")
halaman = h2.number_input("Halaman", min_value=1, max_value=n_hal, value=1, step=1, disabled=n_hal == 1)
h3.download_button("Download CSV", data=export.csv_pelanggan(tabel), file_name=f"customeriq_run{run['run_id']}_pelanggan.csv",
                   mime="text/csv", on_click="ignore", icon=":material/download:", width="stretch", disabled=n == 0,
                   key="unduh_pelanggan",
                   help="Mengunduh seluruh pelanggan hasil pencarian dan filter yang sedang aktif (bukan hanya halaman ini), "
                        "dengan urutan yang sama seperti tabel.")
awal = (halaman - 1) * ukuran
potong = tabel.iloc[awal:awal + ukuran]
h1.caption(f"Menampilkan {metrics.angka(awal + 1 if n else 0)} sampai {metrics.angka(awal + len(potong))} dari {metrics.angka(n)} pelanggan"
           + (f" (disaring dari {metrics.angka(len(df))})" if n != len(df) else ""))

pilihan = None
if n == 0:
    metrics.keadaan_kosong("Tidak ada pelanggan yang cocok", "Ubah kata pencarian atau kosongkan filter segmen.")
else:
    tampil = potong[["CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Segmen"]].rename(columns={"Segmen": "Segment Name"})
    kunci = f"tabel_{run['run_id']}_{cari}_{'-'.join(segmen_pilih)}_{urut_kolom}_{arah}_{halaman}"
    ev = st.dataframe(tampil, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key=kunci,
                      column_config={
                          "CustomerID": st.column_config.NumberColumn("Customer ID", format="%d"),
                          "Recency": st.column_config.NumberColumn("Recency (hari)", format="%d"),
                          "Frequency": st.column_config.NumberColumn("Frequency", format="%d"),
                          "Monetary": st.column_config.NumberColumn("Monetary (£)", format="£%.2f"),
                          "Cluster": st.column_config.NumberColumn("Cluster", format="%d")})
    st.caption("Klik satu baris untuk melihat detail pelanggan. Nilai Recency dihitung terhadap tanggal acuan dataset.")
    baris = ev.selection.rows if ev is not None else []
    if baris:
        pilihan = potong.iloc[baris[0]]
    elif cari and cari.isdigit() and len(tabel) == 1:
        pilihan = tabel.iloc[0]

# Grafik
st.markdown("### Analisis pelanggan")
if segmen_pilih:
    st.caption(f"Grafik di bawah hanya memuat segmen: {', '.join(segmen_pilih)}.")
if dis.empty:
    metrics.keadaan_kosong("Tidak ada data untuk grafik", "Pilih setidaknya satu segmen yang punya pelanggan.")
else:
    prof_dis = pipeline.profil_segmen(dis)
    a1, a2 = st.columns(2)
    with a1:
        with layout.kartu("top"):
            metrics.judul_kartu("Top Customers by Monetary Value", "10 pelanggan dengan total belanja terbesar")
            st.plotly_chart(charts.top_pelanggan(dis, warna), config=charts.CONFIG, theme=None)
    with a2:
        with layout.kartu("kontribusi"):
            metrics.judul_kartu("Customer Contribution by Segment", "Porsi pelanggan dibanding porsi pendapatan")
            st.plotly_chart(charts.kontribusi_segmen(prof_dis, 360), config=charts.CONFIG, theme=None)
    b1, b2 = st.columns(2)
    with b1:
        with layout.kartu("freq"):
            metrics.judul_kartu("Purchase Frequency Distribution", "Jumlah pelanggan menurut jumlah invoice")
            st.plotly_chart(charts.histogram(dis, "Frequency", "Frequency (invoice)", styles.UNGU, 300, integer=True), config=charts.CONFIG, theme=None)
    with b2:
        with layout.kartu("rec"):
            metrics.judul_kartu("Recency Distribution", "Jumlah pelanggan menurut hari sejak belanja terakhir")
            st.plotly_chart(charts.histogram(dis, "Recency", "Recency (hari)", styles.UNGU_TUA, 300, potong_persentil=1.0, integer=True), config=charts.CONFIG, theme=None)

# Detail pelanggan
st.markdown("### Customer Detail")
if pilihan is None:
    metrics.keadaan_kosong("Belum ada pelanggan yang dipilih", "Klik satu baris pada tabel, atau cari ID pelanggan secara lengkap.")
else:
    cid, seg = int(pilihan["CustomerID"]), pilihan["Segmen"]
    r, f, m = float(pilihan["Recency"]), float(pilihan["Frequency"]), float(pilihan["Monetary"])
    med_seg = profil_semua.loc[seg]
    with layout.kartu("detail"):
        st.markdown(f'<span style="font-size:1.25rem;font-weight:800">Pelanggan {cid}</span> &nbsp;{metrics.pill(seg, warna[seg])}', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Recency", f"{metrics.angka(r)} hari", f"{metrics.angka(r - med_seg['Recency_med'], 0)} vs median segmen", delta_color="inverse")
        d2.metric("Frequency", f"{metrics.angka(f)} invoice", f"{metrics.angka(f - med_seg['Frequency_med'], 0)} vs median segmen")
        d3.metric("Monetary", metrics.uang(m), f"{metrics.uang(m - med_seg['Monetary_med'])} vs median segmen")
        if pd.notna(pilihan.get("R")):
            d4.metric("Skor RFM (1 sampai 5)", pilihan["SkorRFM"], help="Skor kuintil di dalam dataset ini (5 = terbaik). Pembanding berbasis aturan, bukan keluaran K-Means.")
        e1, e2 = st.columns([1, 1])
        with e1:
            pr = (df["Recency"] > r).mean() * 100          # persentase pelanggan yang terakhir belanjanya lebih lama
            pf = (df["Frequency"] < f).mean() * 100
            pm = (df["Monetary"] < m).mean() * 100
            st.markdown("**Posisi terhadap seluruh pelanggan**")
            st.plotly_chart(charts.persentil_pelanggan({"Recency (lebih baru)": pr, "Frequency": pf, "Monetary": pm}), config=charts.CONFIG, theme=None)
            if pd.notna(pilihan.get("SegmenAturan")):
                st.caption(f"Segmen berbasis aturan skor RFM (pembanding): {pilihan['SegmenAturan']}")
        with e2:
            a = metrics.interpretasi_pelanggan(r, f, m, g)
            st.markdown("**Interpretasi perilaku**")
            st.markdown(a["interpretasi"])
            metrics.tampilkan_rekomendasi(a)
        trx = database.muat_transaksi_pelanggan(run["run_id"], cid) if run["n_baris_transaksi"] else pd.DataFrame()
        if len(trx):
            st.markdown("**Invoice terakhir**")
            st.dataframe(trx, hide_index=True, width="stretch", column_config={
                "Total": st.column_config.NumberColumn(format="£%.2f"), "Jumlah_barang": st.column_config.NumberColumn("Jumlah barang", format="%d")})
        else:
            st.caption("Riwayat transaksi per invoice tidak tersedia karena run ini tidak menyimpan transaksi per baris.")
