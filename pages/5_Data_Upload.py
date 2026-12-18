"""Data Upload: unggah, validasi, bersihkan, segmentasi, dan simpan dataset transaksi ke SQLite."""
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from backend.app.services.prediction_service import PredictionService
from components import charts, config, database, layout, metrics, pipeline, styles

layout.siapkan_halaman()
layout.header_halaman("Data Upload", "Unggah dataset transaksi, periksa kualitasnya, lalu proses menjadi segmen pelanggan dan simpan hasilnya.")

LOKAL = pipeline.ROOT_DIR / "data" / "Online_Retail.csv"
DIR_CUSTOM = config.custom_models_dir()   # produksi: $CUSTOMERIQ_DATA_DIR/models/custom; lokal: models/custom


@st.cache_data(show_spinner="Membaca CSV dan memeriksa kualitas data...", max_entries=2)
def _analisis_awal(data: bytes):
    df = pipeline.baca_csv(data)
    hilang = pipeline.kolom_hilang(df)
    return df, hilang, (None if hilang else pipeline.audit_kualitas(df))


@st.cache_data(show_spinner="Membersihkan data (menyamakan pembatalan dengan pasangan pembeliannya)...", max_entries=2)
def _bersih(data: bytes, kode_produk: bool):
    return pipeline.bersihkan(_analisis_awal(data)[0], kode_produk)


@st.cache_resource(show_spinner=False)
def _service():
    return PredictionService()


try:
    svc, galat_model = _service(), None
except Exception as e:  # model hilang, hash tidak cocok, dsb.
    svc, galat_model = None, f"{type(e).__name__}: {e}"

# Pesan sukses dari penyimpanan sebelumnya
if st.session_state.get("notif_simpan"):
    st.success(st.session_state.pop("notif_simpan"), icon=":material/check_circle:")

# ----------------------------------------------------------------------------
# 1. Unggah
# ----------------------------------------------------------------------------
with layout.kartu("unggah"):
    metrics.judul_kartu("1. Unggah dataset", "Format yang didukung: CSV transaksi retail dengan satu baris per item (seperti dataset Online Retail).")
    sumber = "Unggah file"
    if LOKAL.exists():
        sumber = st.radio("Sumber data", ["Unggah file", "Pakai data/Online_Retail.csv"], horizontal=True)
    berkas = st.file_uploader("Seret file CSV ke sini atau klik untuk memilih", type=["csv"], accept_multiple_files=False) if sumber == "Unggah file" else None
    with st.expander("Kolom yang dibutuhkan"):
        st.markdown(
            "**Wajib:** `InvoiceNo`, `StockCode`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`.  \n"
            "**Opsional:** `Description`, `Country`.  \n"
            "Invoice berawalan `C` dianggap pembatalan. Tanggal dibaca dalam format Online Retail (`12/1/10 8:26`) atau `YYYY-MM-DD`. "
            "Mata uang diasumsikan sama dengan data latih (GBP).")

if sumber == "Unggah file":
    data, nama_berkas = (berkas.getvalue(), berkas.name) if berkas is not None else (None, None)
else:
    data, nama_berkas = LOKAL.read_bytes(), LOKAL.name

if data is None:
    st.session_state.pop("hasil_proses", None)
    st.caption("Status unggahan: belum ada file.")
else:
    try:
        df_mentah, hilang, au = _analisis_awal(data)
    except Exception as e:
        st.error(f"File tidak bisa dibaca sebagai CSV: {e}", icon=":material/error:")
        st.stop()
    st.caption(f"Status unggahan: **{nama_berkas}** terbaca ({metrics.angka(len(df_mentah))} baris, {df_mentah.shape[1]} kolom).")

    if hilang:
        st.error("Struktur kolom tidak sesuai. Kolom wajib yang tidak ditemukan: " + ", ".join(f"`{k}`" for k in hilang) +
                 f". Kolom pada file: {', '.join(map(str, df_mentah.columns))}.", icon=":material/error:")
        st.stop()

    # ------------------------------------------------------------------------
    # 2. Pratinjau
    # ------------------------------------------------------------------------
    with layout.kartu("pratinjau"):
        metrics.judul_kartu("2. Pratinjau data", f"{metrics.angka(au['baris'])} baris dan {au['kolom']} kolom. Menampilkan 10 baris pertama.")
        st.dataframe(df_mentah.head(10), hide_index=True, width="stretch")
        with st.expander("Nama kolom dan tipe data"):
            st.dataframe(au["dtypes"], hide_index=True, width="stretch")

    # ------------------------------------------------------------------------
    # 3. Kualitas data
    # ------------------------------------------------------------------------
    st.markdown("### 3. Kualitas data")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        metrics.kartu_kpi("Total Transactions", metrics.angka(au["baris"]), "baris transaksi mentah")
    with s2:
        metrics.kartu_kpi("Unique Customers", metrics.angka(au["pelanggan_unik"]), "punya CustomerID")
    with s3:
        awal, akhir = au["tanggal_awal"], au["tanggal_akhir"]
        metrics.kartu_kpi("Date Range", f"{awal:%d %b %Y}" if pd.notna(awal) else "-", f"sampai {akhir:%d %b %Y}" if pd.notna(akhir) else "tanggal tidak terbaca", kecil=True)
    with s4:
        metrics.kartu_kpi("Transaction Value", metrics.uang_ringkas(au["nilai_transaksi"]), "baris valid, sebelum pembersihan pembatalan")

    masalah = [("Data duplikat", au["duplikat"], "Dibuang"), ("Tanpa CustomerID", au["tanpa_customer_id"], "Dibuang (tak bisa diatribusikan ke pelanggan)"),
               ("Transaksi pembatalan (invoice C)", au["pembatalan"], "Dibuang bersama pembelian pasangannya"),
               ("Quantity tidak valid (tidak berawalan C)", au["qty_tidak_valid"], "Dibuang"), ("UnitPrice tidak valid (nol, negatif, atau kosong)", au["harga_tidak_valid"], "Dibuang"),
               ("Kode non-produk (ongkir, diskon, biaya)", au["kode_non_produk"], "Dibuang bila aturan kode produk aktif"),
               ("Tanggal tidak terbaca", au["tanggal_gagal"], "Dibuang")]
    q1, q2 = st.columns([1.2, 1])
    with q1:
        with layout.kartu("masalah"):
            metrics.judul_kartu("Catatan kualitas", "Jumlah baris menurut jenis masalah")
            st.dataframe(pd.DataFrame(masalah, columns=["Pemeriksaan", "Jumlah baris", "Penanganan"]), hide_index=True, width="stretch",
                         column_config={"Jumlah baris": st.column_config.NumberColumn(format="%d")})
    with q2:
        with layout.kartu("missing"):
            metrics.judul_kartu("Nilai kosong per kolom")
            st.dataframe(au["missing"].rename(columns={"kolom": "Kolom", "kosong": "Kosong", "persen": "%"}), hide_index=True, width="stretch")

    tgl_buruk = au["tanggal_gagal"] > 0.5 * au["baris"]
    if tgl_buruk:
        st.error("Status validasi: tidak valid. Lebih dari separuh tanggal tidak terbaca. Periksa kolom InvoiceDate.", icon=":material/error:")
        st.stop()
    elif any(m[1] for m in masalah):
        st.warning("Status validasi: dapat diproses. Ada baris bermasalah yang akan dibuang saat pembersihan (lihat tabel di atas).", icon=":material/warning:")
    else:
        st.success("Status validasi: struktur dan isi data valid.", icon=":material/check_circle:")

    # ------------------------------------------------------------------------
    # 4. Proses
    # ------------------------------------------------------------------------
    st.markdown("### 4. Proses dataset")
    with layout.kartu("opsi"):
        metrics.judul_kartu("Pilih cara segmentasi",
                            "Menetapkan cluster dengan model yang sudah ada berbeda dengan melatih model baru. Keduanya disimpan sebagai run baru dan tidak menimpa hasil lama.")
        modus = st.radio("Mode segmentasi", ["Pakai model terlatih", "Latih model custom"], horizontal=True, label_visibility="collapsed")
        pretrained = modus == "Pakai model terlatih"
        if pretrained:
            st.markdown("Pelanggan di dataset ini **dimasukkan ke cluster model yang sudah dilatih** pada Online Retail. Preprocessing (log1p dan StandardScaler) "
                        "ada di dalam model. Cocok untuk data dengan skala dan perilaku serupa. Model tidak dilatih ulang dan file model tidak diubah.")
            if svc is None:
                st.error(f"Model terlatih tidak bisa dipakai: {galat_model}", icon=":material/error:")
            k = None
        else:
            st.markdown("Model K-Means **dilatih baru** dari dataset ini (log1p, StandardScaler, lalu K-Means). Kualitasnya dievaluasi lebih dulu, "
                        "dan model disimpan sebagai file terpisah di `models/custom/`. Model terlatih awal tidak tersentuh.")
            k = st.slider("Jumlah cluster (K)", 2, 8, 4, help="Pilih berdasarkan evaluasi yang muncul setelah proses, bukan hanya angka bawaan.")
        pct_kode = pipeline.persen_kode_produk(df_mentah)
        kode_produk = st.checkbox("Buang kode non-produk (StockCode bukan 5 digit)", value=pct_kode >= 0.5,
                                  help="Aturan dataset Online Retail. Matikan bila kode produk Anda berformat lain.")
        if pct_kode < 0.5 and kode_produk:
            st.warning("Kurang dari separuh StockCode berformat 5 digit. Aturan ini akan membuang banyak baris.")
        simpan_trx = st.checkbox("Simpan transaksi per baris (untuk tren bulanan dan riwayat invoice)", value=True)
        sig = (nama_berkas, len(data), hashlib.md5(data[:4096]).hexdigest(), pretrained, k, kode_produk)
        siap = not (pretrained and svc is None)
        jalan = st.button("Proses dataset", type="primary", disabled=not siap)

    if jalan:
        try:
            with st.spinner("Membersihkan data, menghitung RFM, dan membentuk segmen..."):
                bersih, log = _bersih(data, kode_produk)
                rfm, acuan = pipeline.hitung_rfm(bersih)
                if pretrained:
                    seg, info = pipeline.segmentasi_model_terlatih(rfm, svc)
                    hasil = {"seg": seg, "info": info, "model": None}
                else:
                    model, seg, usulan, evalk = pipeline.latih_custom(rfm, k)
                    hasil = {"seg": seg, "usulan": usulan, "evalk": evalk, "model": model}
            hasil.update(sig=sig, log=log, bersih=bersih, acuan=acuan, nama_berkas=nama_berkas, pretrained=pretrained, k=k)
            st.session_state["hasil_proses"] = hasil
        except ValueError as e:
            st.session_state.pop("hasil_proses", None)
            st.error(f"Pemrosesan dihentikan: {e}", icon=":material/error:")
        except Exception as e:
            st.session_state.pop("hasil_proses", None)
            st.error(f"Terjadi kesalahan saat memproses: {type(e).__name__}: {e}", icon=":material/error:")

    h = st.session_state.get("hasil_proses")
    if h and h["sig"] != sig:
        h = None
        st.session_state.pop("hasil_proses", None)

    # ------------------------------------------------------------------------
    # 5. Tinjau dan simpan
    # ------------------------------------------------------------------------
    if h:
        st.markdown("### 5. Tinjau hasil sebelum disimpan")
        seg = h["seg"].copy()
        with layout.kartu("log"):
            metrics.judul_kartu("Langkah pembersihan", f"Tanggal acuan Recency: {h['acuan']:%d %b %Y} (sehari setelah transaksi terakhir, sama seperti saat pelatihan).")
            st.dataframe(h["log"].rename(columns={"tahap": "Tahap", "sisa_baris": "Sisa baris", "dibuang": "Dibuang"}), hide_index=True, width="stretch")

        if h["pretrained"]:
            nama_seg = {int(c): v for c, v in svc.label.items()}
            seg["Segmen"] = seg["Cluster"].map(nama_seg)
            luar = h["info"]["di_luar_rentang_persen"]
            if any(v > 5 for v in luar.values()):
                st.warning("Sebagian pelanggan berada di luar rentang data latih (" + ", ".join(f"{f}: {metrics.angka(v, 1)}%" for f, v in luar.items()) +
                           "). Model terlatih kurang andal untuk mereka. Pertimbangkan mode custom.", icon=":material/warning:")
            else:
                st.caption("Rentang RFM dataset ini kompatibel dengan data latih (di luar rentang: " + ", ".join(f"{f} {metrics.angka(v, 1)}%" for f, v in luar.items()) + ").")
            if h["info"]["silhouette_data_ini"] is not None:
                st.caption(f"Silhouette model terlatih pada dataset ini: {metrics.angka(h['info']['silhouette_data_ini'], 3)} (data latih: {metrics.angka(svc.metadata['metrik_validasi']['silhouette'], 3)}).")
        else:
            ev = h["evalk"]
            with layout.kartu("evalk"):
                metrics.judul_kartu("Evaluasi jumlah cluster", f"Silhouette K={h['k']}: {metrics.angka(float(ev.loc[ev['K'] == h['k'], 'silhouette'].iloc[0]), 3)}. Tinjau elbow dan silhouette sebelum menyimpan.")
                st.plotly_chart(charts.elbow(ev.to_dict("records"), h["k"], 260), config=charts.CONFIG, theme=None)
            prof = pipeline.profil_segmen(seg.assign(Segmen=seg["Cluster"].astype(str))).reset_index(drop=True).set_index("Cluster").sort_index()
            editor = pd.DataFrame({"Cluster": prof.index, "Nama segmen": [h["usulan"][int(c)] for c in prof.index], "Pelanggan": prof["Pelanggan"].to_numpy(),
                                   "Recency median": prof["Recency_med"].to_numpy(), "Frequency median": prof["Frequency_med"].to_numpy(),
                                   "Monetary median": prof["Monetary_med"].to_numpy()})
            with layout.kartu("nama"):
                metrics.judul_kartu("Beri nama segmen", "Usulan nama dibuat dari median RFM. Itu label manual, bukan keluaran K-Means. Tinjau dan ubah bila perlu.")
                edit = st.data_editor(editor, hide_index=True, width="stretch", key=f"edit_{hash(h['sig'])}",
                                      disabled=[c for c in editor.columns if c != "Nama segmen"],
                                      column_config={"Recency median": st.column_config.NumberColumn(format="%.0f"), "Frequency median": st.column_config.NumberColumn(format="%.0f"),
                                                     "Monetary median": st.column_config.NumberColumn(format="£%.0f")})
            nama_seg = {int(r["Cluster"]): str(r["Nama segmen"]).strip() for _, r in edit.iterrows()}
            seg["Segmen"] = seg["Cluster"].map(nama_seg)

        nama_ok = all(nama_seg.values()) and len(set(nama_seg.values())) == len(nama_seg)
        if not nama_ok:
            st.error("Nama segmen tidak boleh kosong dan harus berbeda satu sama lain.", icon=":material/error:")

        prof_h = pipeline.profil_segmen(seg)
        with layout.kartu("ringkas"):
            metrics.judul_kartu("Ringkasan segmen", f"{metrics.angka(len(seg))} pelanggan, {metrics.angka(int(seg['Frequency'].sum()))} invoice, {metrics.uang_ringkas(seg['Monetary'].sum())}")
            st.dataframe(prof_h.drop(columns=["Cluster", "Total"]).rename(columns={"Pelanggan": "Pelanggan"}), width="stretch",
                         column_config={"%Pelanggan": st.column_config.NumberColumn(format="%.1f%%"), "%Pendapatan": st.column_config.NumberColumn(format="%.1f%%"),
                                        **{c: st.column_config.NumberColumn(format="%.1f") for c in prof_h.columns if c.endswith(("_mean", "_med"))}})

        nama_default = ("Terlatih" if h["pretrained"] else f"Custom K={h['k']}") + f": {h['nama_berkas']}"
        nama_run = st.text_input("Nama run", value=nama_default, max_chars=80)
        if st.button("Simpan hasil sebagai run baru", type="primary", disabled=not nama_ok or not nama_run.strip()):
            with st.spinner("Menyimpan ke SQLite..."):
                if h["pretrained"]:
                    mt = svc.metadata
                    dasar = database.run_pretrained_pertama()
                    evaluasi = {"preprocessing": mt["preprocessing"], "k_terpilih": mt["n_clusters"],
                                "metrik": {"silhouette": mt["metrik_validasi"]["silhouette"], "davies_bouldin": mt["metrik_validasi"]["davies_bouldin"],
                                           "calinski_harabasz": mt["metrik_validasi"]["calinski_harabasz"], "stabilitas_ari": mt["metrik_validasi"]["stabilitas_ari"],
                                           "cluster_terkecil_pct": mt["metrik_validasi"]["cluster_terkecil_persen"]},
                                "elbow": (dasar or {}).get("evaluasi", {}).get("elbow", []), "catatan_k": (dasar or {}).get("evaluasi", {}).get("catatan_k"),
                                "silhouette_data_ini": h["info"]["silhouette_data_ini"]}
                    meta_run = {"mode": "pretrained", "model_versi": mt["versi"], "model_path": "models/model_kmeans.pkl",
                                "label": {str(c): n for c, n in nama_seg.items()}, "silhouette": h["info"]["silhouette_data_ini"], "evaluasi": evaluasi}
                else:
                    DIR_CUSTOM.mkdir(parents=True, exist_ok=True)
                    dasar_cap, urut = datetime.now().strftime("%Y%m%d_%H%M%S"), 1
                    while True:      # mode "xb": gagal bila file sudah ada, jadi artifact lama tidak pernah tertimpa
                        cap = dasar_cap if urut == 1 else f"{dasar_cap}_{urut}"
                        pkl = DIR_CUSTOM / f"model_custom_{cap}.pkl"
                        if pkl.with_suffix(".json").exists():
                            urut += 1
                            continue
                        try:
                            with open(pkl, "xb") as f:
                                joblib.dump(h["model"], f)
                            break
                        except FileExistsError:
                            urut += 1
                    ev = h["evalk"]
                    baris_k = ev[ev["K"] == h["k"]].iloc[0]
                    evaluasi = {"preprocessing": "log1p + StandardScaler", "k_terpilih": h["k"],
                                "metrik": {"silhouette": float(baris_k["silhouette"]), "davies_bouldin": float(baris_k["davies_bouldin"]),
                                           "calinski_harabasz": float(baris_k["calinski_harabasz"]), "cluster_terkecil_pct": float(baris_k["cluster_terkecil_pct"])},
                                "elbow": ev.to_dict("records"),
                                "catatan_k": f"K={h['k']} dipilih pengguna setelah meninjau elbow dan silhouette. Nama segmen adalah label manual."}
                    (DIR_CUSTOM / f"model_custom_{cap}.json").write_text(json.dumps({
                        "nama_model": nama_run.strip(), "dilatih_pada": cap, "fitur": pipeline.FITUR, "n_clusters": h["k"], "preprocessing": evaluasi["preprocessing"],
                        "random_state": pipeline.RANDOM_STATE, "label_cluster": {str(c): n for c, n in nama_seg.items()},
                        "sha256_model": hashlib.sha256(pkl.read_bytes()).hexdigest(),
                        "versi_library": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
                        "catatan": "Label segmen adalah nama manual. Tinjau ulang bila model dilatih ulang."}, indent=2, ensure_ascii=False), encoding="utf-8")
                    meta_run = {"mode": "custom", "model_versi": f"custom-{cap}", "model_path": str(pkl.relative_to(config.custom_root())),
                                "label": {str(c): n for c, n in nama_seg.items()}, "silhouette": float(baris_k["silhouette"]), "evaluasi": evaluasi}
                meta_run.update(nama=nama_run.strip(), sumber=h["nama_berkas"], tanggal_acuan=f"{h['acuan']:%Y-%m-%d}",
                                catatan=None if simpan_trx else "Transaksi per baris tidak disimpan.")
                run_id = database.simpan_run(meta_run, seg, h["bersih"] if simpan_trx else None)
            layout.set_run_aktif(run_id)
            st.session_state.pop("hasil_proses", None)
            st.session_state["notif_simpan"] = f"Run {run_id} tersimpan dan sekarang aktif. Buka Overview atau Segmentation dari menu atas untuk melihat hasilnya."
            st.rerun()

# ----------------------------------------------------------------------------
# Riwayat run
# ----------------------------------------------------------------------------
st.markdown("### Riwayat segmentasi")
runs = database.daftar_run() if database.stempel() else pd.DataFrame()
if runs.empty:
    metrics.keadaan_kosong("Belum ada run tersimpan", "Proses dataset di atas, lalu simpan hasilnya.")
else:
    with layout.kartu("riwayat"):
        t = runs[["run_id", "nama", "mode", "dibuat_pada", "n_pelanggan", "n_cluster", "silhouette", "n_baris_transaksi"]].copy()
        t["mode"] = t["mode"].map({"pretrained": "Model terlatih", "custom": "Model custom"})
        st.dataframe(t.rename(columns={"run_id": "Run", "nama": "Nama", "mode": "Mode", "dibuat_pada": "Dibuat", "n_pelanggan": "Pelanggan",
                                       "n_cluster": "Cluster", "silhouette": "Silhouette", "n_baris_transaksi": "Baris transaksi"}),
                     hide_index=True, width="stretch", column_config={"Silhouette": st.column_config.NumberColumn(format="%.3f")})
        awal = database.run_pretrained_pertama()
        p1, p2, p3 = st.columns([1.5, 1, 1])
        pilih = p1.selectbox("Pilih run", [int(i) for i in runs["run_id"]], format_func=lambda i: f"Run {i}: {runs.loc[runs['run_id'] == i, 'nama'].iloc[0]}", key="riwayat_pilih")
        if p2.button("Jadikan aktif", width="stretch"):
            layout.set_run_aktif(pilih)
            st.rerun()
        terlindung = awal is not None and pilih == awal["run_id"]
        konfirm = p3.checkbox("Konfirmasi hapus", disabled=terlindung, help="Run awal dilindungi karena dipakai sebagai acuan di halaman Prediction." if terlindung else None)
        if p3.button("Hapus run", disabled=terlindung or not konfirm, width="stretch"):
            database.hapus_run(pilih)
            st.session_state.pop("run_id_aktif", None)
            st.session_state["versi_pilih"] = st.session_state.get("versi_pilih", 0) + 1
            st.rerun()
