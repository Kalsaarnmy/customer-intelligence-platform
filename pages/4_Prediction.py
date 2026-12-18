"""Prediction: menempatkan nilai RFM satu pelanggan ke cluster model terlatih.

Ini penentuan segmen (cluster assignment), bukan prediksi churn, pembelian berikutnya, atau pendapatan.
"""
import pandas as pd
import streamlit as st

from backend.app.services.prediction_service import ArtifactTidakValid, InputTidakValid, PredictionService
from components import charts, database, layout, metrics, model_run, pipeline, styles

layout.siapkan_halaman()
layout.header_halaman("Prediction", "Tentukan segmen seorang pelanggan dari nilai Recency, Frequency, dan Monetary memakai model K-Means yang sudah dilatih.")


@st.cache_resource(show_spinner="Memuat model...")
def muat_service() -> PredictionService:
    """Model terlatih bawaan. Hanya dipakai bila database belum punya run sama sekali."""
    return PredictionService()


@st.cache_resource(show_spinner="Memuat model run...")
def muat_model_run(run_id: int, jejak: tuple) -> model_run.ModelRun:
    """Model milik satu run. `jejak` (lokasi, ukuran, waktu ubah file) ikut menjadi kunci cache supaya file yang
    berubah atau hilang tidak dilayani dari cache lama."""
    return model_run.muat_model_run(run_id)


def _gagal(judul: str, pesan: str) -> None:
    metrics.keadaan_kosong(judul, pesan)
    st.stop()


daftar = model_run.daftar_model()
mr = None
if daftar.empty:       # belum ada run: perilaku lama, model terlatih bawaan
    try:
        svc = muat_service()
    except FileNotFoundError as e:
        _gagal("Model belum tersedia", f"{e}")
    except ArtifactTidakValid as e:
        _gagal("File model tidak valid", f"{e} Latih ulang model lewat notebook atau pulihkan file dari repositori.")
    except Exception as e:  # pickle rusak, versi library tidak cocok, dsb.
        _gagal("Model tidak bisa dimuat", f"{type(e).__name__}: {e}")
    info_model = "Model terlatih bawaan (belum ada run tersimpan)"
else:
    ids = [int(i) for i in daftar["run_id"]]
    nama_run = {int(r.run_id): (r.nama, r.mode) for r in daftar.itertuples()}
    if st.session_state.get("pred_run_id") not in ids:      # run yang dipilih sebelumnya sudah dihapus
        st.session_state.pop("pred_run_id", None)
    with layout.kartu("model"):
        pilih = st.selectbox("Model yang dipakai", ids, index=ids.index(layout._run_id_aktif(daftar)), key="pred_run_id",
                             format_func=lambda i: model_run.label_pilihan(i, *nama_run[i]),
                             help="Tiap run punya modelnya sendiri: model terlatih bawaan atau model custom hasil Data Upload. "
                                  "Prediksi selalu memakai model, preprocessing, dan label milik run yang dipilih di sini.")
        try:
            mr = muat_model_run(pilih, model_run.jejak_artifact(pilih))
        except (ArtifactTidakValid, FileNotFoundError) as e:
            _gagal("Model run ini tidak bisa dipakai", f"{e} Pilih run lain, atau proses ulang datasetnya di Data Upload.")
        except ValueError as e:
            _gagal("Run tidak valid", f"{e}")
        except Exception as e:
            _gagal("Model tidak bisa dimuat", f"{type(e).__name__}: {e}")
        svc = mr.svc
        info_model = f"{mr.judul} ({mr.mode_teks.lower()}, {svc.n_cluster} segmen)"
        st.caption(f"Model yang sedang dipakai: **{mr.judul}** · {mr.mode_teks} · versi {svc.versi_model}")

meta = svc.metadata
if mr is None or mr.run["mode"] == "pretrained":
    profil_meta, n_latih = meta["profil_segmen"], meta["n_pelanggan_latih"]
    # Data pembanding: pelanggan latih (run model terlatih pertama). Dipakai untuk median acuan dan sebaran.
    baseline = database.run_pretrained_pertama() if database.stempel() else None
    ref_run = baseline["run_id"] if baseline else None
else:                   # model custom: pelanggan latihnya adalah data run itu sendiri
    profil_meta, n_latih, ref_run = pipeline.profil_segmen(mr.pelanggan).to_dict("index"), int(mr.run["n_pelanggan"]), mr.run["run_id"]
warna = styles.warna_segmen(svc.label[k] for k in sorted(svc.label))

df_ref = layout._muat_pelanggan(ref_run, database.stempel()) if ref_run else None
ref = pipeline.ringkasan_global(df_ref) if df_ref is not None and len(df_ref) else None

kiri, kanan = st.columns([1, 1.5])
with kiri:
    with layout.kartu("form"):
        metrics.judul_kartu("Masukkan nilai RFM", "Gunakan nilai asli, bukan yang sudah di-log atau di-scale. Model menanganinya sendiri.")
        d = ref or {"R_med": 30, "F_med": 3, "M_med": 800}
        with st.form("form_prediksi"):
            recency = st.number_input("Recency (hari sejak belanja terakhir)", min_value=0, value=int(d["R_med"]), step=1)
            frequency = st.number_input("Frequency (jumlah invoice)", min_value=1, value=max(1, int(d["F_med"])), step=1)
            monetary = st.number_input("Monetary (total belanja, £)", min_value=0.01, value=float(round(d["M_med"], 2)), step=10.0, format="%.2f")
            kirim = st.form_submit_button("Predict Customer Segment", type="primary", width="stretch")
        acuan = f" Recency dihitung terhadap tanggal acuan {mr.run['tanggal_acuan']}." if mr is not None and mr.run.get("tanggal_acuan") else ""
        versi = svc.versi_model if svc.versi_model.startswith("custom") else f"v{svc.versi_model}"
        st.caption(f"Nilai awal formulir adalah median pelanggan latih. Model {versi}, dilatih pada "
                   f"{metrics.angka(n_latih)} pelanggan.{acuan}")

with kanan:
    if not kirim:
        metrics.keadaan_kosong("Belum ada hasil", "Isi nilai RFM di kiri lalu tekan Predict Customer Segment.")
        st.stop()
    try:
        hasil = svc.predict_one(recency, frequency, monetary)
    except InputTidakValid as e:
        st.error(f"Input tidak valid: {e}", icon=":material/error:")
        st.stop()
    except Exception as e:
        st.error(f"Prediksi gagal: {type(e).__name__}: {e}", icon=":material/error:")
        st.stop()

    seg = hasil["segmen"]
    ps = profil_meta.get(seg, {})
    with layout.kartu("hasil"):
        st.markdown(f'<div style="color:{styles.TEKS_REDUP};font-size:.85rem">Segmen pelanggan</div>'
                    f'<div style="margin:.2rem 0 .5rem 0">{metrics.pill(seg, warna[seg]).replace("font-size:.82rem", "font-size:1.2rem")}</div>',
                    unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Cluster", hasil["cluster"])
        r2.metric("Recency", f"{metrics.angka(recency)} hari")
        r3.metric("Frequency", f"{metrics.angka(frequency)}x")
        r4.metric("Monetary", metrics.uang(monetary, 2))
        st.caption(f"Dihitung oleh {info_model}.")
        for p in hasil["peringatan"]:
            st.warning(p, icon=":material/warning:")
        if hasil["dekat_batas"]:
            st.info(f"Pelanggan ini hampir sama dekatnya ke dua segmen (rasio jarak {metrics.angka(hasil['rasio_jarak'], 2)}). "
                    "Anggap segmennya sebagai kemungkinan, bukan kepastian.", icon=":material/info:")
        else:
            st.caption(f"Rasio jarak ke pusat cluster terdekat dibanding kedua terdekat: {metrics.angka(hasil['rasio_jarak'], 2)} "
                       f"(di bawah {metrics.angka(svc.ambang_batas, 2)} berarti tidak berada dekat batas).")

    if ps:
        with layout.kartu("karakter"):
            metrics.judul_kartu(f"Karakteristik segmen {seg}", "Dari pelanggan latih (median RFM asli)")
            st.markdown(
                '<div class="ciq-stat">'
                f'<div><div class="k">Pelanggan latih</div><div class="v">{metrics.angka(ps["Pelanggan"])}</div></div>'
                f'<div><div class="k">% pelanggan</div><div class="v">{metrics.persen(ps["%Pelanggan"])}</div></div>'
                f'<div><div class="k">Recency median</div><div class="v">{metrics.angka(ps["Recency_med"], 0)} hari</div></div>'
                f'<div><div class="k">Frequency median</div><div class="v">{metrics.angka(ps["Frequency_med"], 0)}x</div></div>'
                f'<div><div class="k">Monetary median</div><div class="v">{metrics.uang(ps["Monetary_med"])}</div></div>'
                '</div>', unsafe_allow_html=True)
            if ref:
                a = metrics.interpretasi_segmen(pd.Series({**ps, "%Pelanggan": ps["%Pelanggan"], "%Pendapatan": ps["%Pendapatan"]}), ref)
                st.markdown(a["interpretasi"])
                metrics.tampilkan_rekomendasi(a)
            else:
                st.caption("Interpretasi dan rekomendasi membutuhkan data pelanggan latih di database. Buka halaman Overview sekali agar data awal dimuat.")

# Posisi masukan di antara pelanggan latih
if df_ref is not None and len(df_ref):
    with layout.kartu("posisi"):
        metrics.judul_kartu("Posisi masukan di antara pelanggan latih", "Bintang kuning adalah nilai yang Anda masukkan")
        s1, s2 = st.columns(2)
        x = s1.selectbox("Sumbu X", pipeline.FITUR, index=0, key="pr_x")
        y = s2.selectbox("Sumbu Y", pipeline.FITUR, index=1, key="pr_y")
        if x != y:
            st.plotly_chart(charts.scatter_cluster(df_ref, x, y, warna, True, 380,
                                                   titik={"Recency": recency, "Frequency": frequency, "Monetary": monetary}),
                            config=charts.CONFIG, theme=None)
        else:
            st.warning("Pilih dua dimensi yang berbeda.")
st.caption("Halaman ini hanya menentukan segmen dengan model yang tersimpan. Tidak ada prediksi churn, pembelian berikutnya, atau pendapatan.")
