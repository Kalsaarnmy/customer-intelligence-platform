"""Pemilihan model per run: prediksi terlatih vs custom, artifact hilang atau rusak, konsistensi preprocessing,
dan memastikan run tidak tertukar."""
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from backend.app.services.prediction_service import ArtifactTidakValid, PredictionService
from components import database, model_run, pipeline
from conftest import ROOT, ubah_run

FITUR = pipeline.FITUR


def _rekaman(df: pd.DataFrame) -> list[dict]:
    return df[FITUR].to_dict("records")


# ---------------------------------------------------------------- 3. prediksi model terlatih
def test_prediksi_model_terlatih_lewat_run(lingkungan):
    mr = model_run.muat_model_run(1)
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    assert mr.run["mode"] == "pretrained" and mr.mode_teks == "Model terlatih"
    assert mr.svc.model_path == (lingkungan / "models" / "model_kmeans.pkl").resolve()
    assert mr.svc.label == {int(k): v for k, v in meta["label_cluster"].items()}
    assert mr.svc.versi_model == meta["versi"]
    for c in meta["contoh_uji"]:
        assert mr.svc.predict_one(c["Recency"], c["Frequency"], c["Monetary"])["segmen"] == c["segmen_diharapkan"]
    # hasilnya sama dengan service bawaan (jalur lama), termasuk rentang peringatan
    lama = PredictionService()
    for c in meta["contoh_uji"]:
        args = (c["Recency"], c["Frequency"], c["Monetary"])
        assert mr.svc.predict_one(*args) == lama.predict_one(*args)


# ---------------------------------------------------------------- 4. prediksi model custom
def test_prediksi_model_custom_memakai_model_custom(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    mr = model_run.muat_model_run(c.run_id)
    bawaan = PredictionService()

    assert mr.run["mode"] == "custom" and mr.mode_teks == "Model custom"
    assert mr.svc.model_path == c.pkl.resolve() and mr.svc.n_cluster == 3
    assert mr.svc.versi_model.startswith("custom-")
    # model, bukan sekadar label: jumlah centroid dan nilainya berbeda dari model terlatih
    assert mr.svc.model.named_steps["kmeans"].cluster_centers_.shape == (3, 3)
    assert bawaan.model.named_steps["kmeans"].cluster_centers_.shape == (4, 3)
    assert np.allclose(mr.svc.model.named_steps["kmeans"].cluster_centers_, c.model.named_steps["kmeans"].cluster_centers_)

    # label memakai pemetaan run custom, bukan pemetaan model terlatih
    assert mr.svc.label == c.label
    hasil = mr.svc.predict_batch(_rekaman(c.seg))
    assert [h["cluster"] for h in hasil] == c.seg["Cluster"].tolist()
    assert [h["segmen"] for h in hasil] == c.seg["Segmen"].tolist()
    assert {h["segmen"] for h in hasil}.isdisjoint({"Setia", "Pemula aktif"})   # nama khas model terlatih tidak muncul
    # data yang sama diberi model terlatih menghasilkan cluster berbeda untuk sebagian pelanggan
    beda = [a["cluster"] != b["cluster"] for a, b in zip(hasil, bawaan.predict_batch(_rekaman(c.seg)))]
    assert any(beda)


def test_rentang_peringatan_model_custom_dari_data_latihnya(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    svc = model_run.muat_model_run(c.run_id).svc
    assert svc.rentang["Monetary"] == {"min": float(c.seg["Monetary"].min()), "max": float(c.seg["Monetary"].max())}
    assert svc.predict_one(10, 3, float(c.seg["Monetary"].max()) * 10)["peringatan"]


# ---------------------------------------------------------------- 5. artifact custom hilang / tidak valid
def test_artifact_custom_hilang_tidak_jatuh_ke_model_terlatih(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    c.pkl.unlink()
    with pytest.raises(ArtifactTidakValid, match="tidak ditemukan"):
        model_run.muat_model_run(c.run_id)


def test_metadata_custom_hilang(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    c.sidecar.unlink()
    with pytest.raises(ArtifactTidakValid, match="Metadata model custom"):
        model_run.muat_model_run(c.run_id)


def test_artifact_custom_rusak_hash_tidak_cocok(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    c.pkl.write_bytes(c.pkl.read_bytes() + b"x")
    with pytest.raises(ArtifactTidakValid, match="Hash model"):
        model_run.muat_model_run(c.run_id)


def test_pickle_rusak_dengan_hash_cocok_ditolak_jelas(lingkungan, buat_run_custom):
    import hashlib
    c = buat_run_custom(k=3, seed=1)
    c.pkl.write_bytes(b"bukan pickle")
    meta = json.loads(c.sidecar.read_text(encoding="utf-8"))
    meta["sha256_model"] = hashlib.sha256(b"bukan pickle").hexdigest()
    c.sidecar.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ArtifactTidakValid, match="tidak bisa dimuat"):
        model_run.muat_model_run(c.run_id)


def test_label_run_berbeda_dari_metadata_model_ditolak(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    label_lain = {str(k): f"X{k}" for k in c.label}
    ubah_run(c.run_id, label_json=json.dumps(label_lain))
    with pytest.raises(ArtifactTidakValid, match="berbeda dari metadata"):
        model_run.muat_model_run(c.run_id)


def test_run_custom_tidak_boleh_menunjuk_model_terlatih(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    ubah_run(c.run_id, model_path="models/model_kmeans.pkl")
    with pytest.raises(ArtifactTidakValid, match="bermode custom"):
        model_run.muat_model_run(c.run_id)


def test_run_terlatih_tidak_boleh_menunjuk_model_custom(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    ubah_run(1, model_path=str(c.pkl.relative_to(lingkungan)))
    with pytest.raises(ArtifactTidakValid, match="bermode model terlatih"):
        model_run.muat_model_run(1)


@pytest.mark.parametrize("lokasi", ["../../../etc/passwd", "../proj_lain/models/x.pkl", "/etc/passwd", "data/model.pkl"])
def test_lokasi_model_di_luar_folder_models_ditolak(lingkungan, buat_run_custom, lokasi):
    c = buat_run_custom(k=3, seed=1)
    ubah_run(c.run_id, model_path=lokasi)
    with pytest.raises(ArtifactTidakValid, match="di luar folder models"):
        model_run.muat_model_run(c.run_id)


def test_run_tanpa_lokasi_model_dan_run_tidak_ada(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    ubah_run(c.run_id, model_path=None)
    with pytest.raises(ArtifactTidakValid, match="tidak mencatat lokasi model"):
        model_run.muat_model_run(c.run_id)
    with pytest.raises(ValueError, match="tidak ditemukan"):
        model_run.muat_model_run(9999)


# ---------------------------------------------------------------- 6. konsistensi preprocessing training vs prediction
def test_preprocessing_prediksi_sama_dengan_training(lingkungan, buat_run_custom):
    c = buat_run_custom(k=4, seed=3)
    svc = model_run.muat_model_run(c.run_id).svc
    X = c.rfm[FITUR].to_numpy(float)

    # 1) scaler di dalam model = log1p lalu StandardScaler yang di-fit pada data latih
    acuan = StandardScaler().fit(np.log1p(X))
    ruang = svc.model.named_steps["prep"].transform(X)
    assert np.allclose(ruang, acuan.transform(np.log1p(X)))
    assert np.allclose(ruang.mean(axis=0), 0, atol=1e-9) and np.allclose(ruang.std(axis=0), 1, atol=1e-9)

    # 2) melatih ulang dengan resep yang sama (random_state sama) menghasilkan cluster yang sama dengan prediksi service
    ulang = pipeline._buat_pipeline(4, n_init=20).fit(X)
    assert np.array_equal(ulang.predict(X), [h["cluster"] for h in svc.predict_batch(c.rfm[FITUR].to_dict("records"))])

    # 3) hasil prediksi service = cluster yang disimpan saat training di SQLite
    tersimpan = database.muat_pelanggan(c.run_id).set_index("CustomerID")
    hasil = svc.predict_batch(_rekaman(tersimpan.reset_index()))
    assert [h["cluster"] for h in hasil] == tersimpan["Cluster"].tolist()


def test_model_dari_run_lain_yang_valid_tetap_ditolak(lingkungan, buat_run_custom):
    """Artifact dengan hash dan metadata yang konsisten, tetapi bukan model run ini, harus terdeteksi."""
    a = buat_run_custom(k=3, seed=1)
    b = buat_run_custom(k=3, seed=2)
    shutil.copy(b.pkl, a.pkl)
    shutil.copy(b.sidecar, a.sidecar)       # hash dan label ikut b, jadi file tampak 'valid' sendiri
    ubah_run(a.run_id, label_json=json.dumps({str(k): v for k, v in b.label.items()}))
    with pytest.raises(ArtifactTidakValid, match="tidak sesuai pemetaan|cluster berbeda"):
        model_run.muat_model_run(a.run_id)


def test_cluster_tersimpan_beda_dari_prediksi_model_ditolak(lingkungan, buat_run_custom):
    """Label konsisten sempurna, tetapi model menghasilkan cluster lain dari yang tersimpan: tetap ditolak."""
    a = buat_run_custom(k=3, seed=1)
    b = buat_run_custom(k=3, seed=2)
    shutil.copy(b.pkl, a.pkl)
    shutil.copy(b.sidecar, a.sidecar)
    ubah_run(a.run_id, label_json=json.dumps({str(k): v for k, v in b.label.items()}))
    with database.koneksi() as con:            # nama segmen mengikuti label b, jadi pemeriksaan label lolos
        for cl, nama in b.label.items():
            con.execute("UPDATE customer_segments SET segmen = ? WHERE run_id = ? AND cluster = ?", (nama, a.run_id, int(cl)))
    with pytest.raises(ArtifactTidakValid, match="cluster berbeda"):
        model_run.muat_model_run(a.run_id)


def test_nama_segmen_tidak_cocok_pemetaan_label_ditolak(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    with database.koneksi() as con:
        con.execute("UPDATE customer_segments SET segmen = 'Salah' WHERE run_id = ? AND cluster = 0", (c.run_id,))
    with pytest.raises(ArtifactTidakValid, match="nama segmen"):
        model_run.muat_model_run(c.run_id)


# ---------------------------------------------------------------- 7. pemilihan run tidak tertukar
def test_pemilihan_run_tidak_tertukar(lingkungan, buat_run_custom):
    a = buat_run_custom(k=3, seed=1, nama="Model A")
    b = buat_run_custom(k=5, seed=2, nama="Model B")
    bawaan = PredictionService()
    titik = [(5, 20, 9000.0), (120, 2, 400.0), (40, 6, 1500.0), (300, 1, 120.0)]

    urutan = [1, a.run_id, b.run_id, a.run_id, 1, b.run_id]          # sengaja berselang-seling
    for rid in urutan:
        mr = model_run.muat_model_run(rid)
        assert mr.run["run_id"] == rid
        assert set(mr.pelanggan["CustomerID"]) == set(database.muat_pelanggan(rid)["CustomerID"])
        if rid == 1:
            ref_model, ref_label, k = bawaan.model, bawaan.label, 4
        else:
            c = a if rid == a.run_id else b
            ref_model, ref_label, k = c.model, c.label, c.k
        assert mr.svc.n_cluster == k and mr.svc.label == ref_label
        for r, f, m in titik:
            ok = int(ref_model.predict(np.array([[r, f, m]], float))[0])
            hasil = mr.svc.predict_one(r, f, m)
            assert (hasil["cluster"], hasil["segmen"]) == (ok, ref_label[ok])
    assert {model_run.muat_model_run(i).svc.n_cluster for i in (1, a.run_id, b.run_id)} == {3, 4, 5}


def test_daftar_model_berasal_dari_riwayat_run(lingkungan, buat_run_custom):
    a = buat_run_custom(k=3, seed=1, nama="Model A")
    d = model_run.daftar_model()
    assert d["run_id"].tolist() == [a.run_id, 1]                        # terbaru lebih dulu
    assert d.set_index("run_id")["mode"].to_dict() == {1: "pretrained", a.run_id: "custom"}
    assert "model custom" in model_run.label_pilihan(a.run_id, "Model A", "custom")


def test_jejak_cache_berubah_saat_artifact_berubah_atau_hilang(lingkungan, buat_run_custom):
    c = buat_run_custom(k=3, seed=1)
    sebelum = model_run.jejak_artifact(c.run_id)
    c.pkl.write_bytes(c.pkl.read_bytes() + b"x")
    assert model_run.jejak_artifact(c.run_id) != sebelum
    c.pkl.unlink()
    assert model_run.jejak_artifact(c.run_id)[2] is None
