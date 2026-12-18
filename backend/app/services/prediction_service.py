"""Prediction service CustomerIQ: memberi segmen pelanggan dari nilai RFM.

Model dan metadata dibuat oleh notebook analisis/notebooks/CustomerIQ_RFM_KMeans.ipynb.
Input selalu berupa nilai RFM ASLI (belum di-log atau di-scale); preprocessing
sudah ada di dalam pipeline model.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]          # .../CustomerIQ
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "model_kmeans.pkl"
DEFAULT_METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
FITUR_MODEL = ["Recency", "Frequency", "Monetary"]       # urutan kolom yang dipelajari model
DEFAULT_AMBANG_DEKAT_BATAS = 0.8                          # sama dengan model terlatih; model custom tidak menyimpan ambang sendiri


class InputTidakValid(ValueError):
    """Nilai RFM tidak valid (negatif, kosong, bukan angka, dsb.)."""


class ArtifactTidakValid(RuntimeError):
    """File model rusak, tidak cocok dengan metadata, atau tidak bisa dimuat."""


class PredictionService:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH,
                 metadata_path: Path | str = DEFAULT_METADATA_PATH, *,
                 label: Mapping[Any, str] | None = None,
                 rentang: Mapping[str, Mapping[str, float]] | None = None,
                 versi: str | None = None) -> None:
        """Muat model dan metadatanya.

        label/rentang/versi opsional: dipakai model custom, yang metadata-nya tidak memuat rentang data latih
        dan versi. Tanpa argumen ini perilakunya sama seperti sebelumnya (model terlatih bawaan).
        """
        model_path, metadata_path = Path(model_path), Path(metadata_path)
        for p in (model_path, metadata_path):
            if not p.exists():
                raise FileNotFoundError(f"File tidak ditemukan: {p}. Jalankan bagian 17 notebook terlebih dulu.")

        try:
            self.metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ArtifactTidakValid(f"Metadata model rusak ({metadata_path.name}): {e}") from e
        if not isinstance(self.metadata, dict) or not self.metadata.get("sha256_model"):
            raise ArtifactTidakValid(f"Metadata {metadata_path.name} tidak memuat sha256_model.")

        # Pastikan file model sama persis dengan yang dicatat saat pelatihan
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.metadata["sha256_model"]:
            raise ArtifactTidakValid("Hash model tidak cocok dengan metadata. File model berubah atau rusak.")

        self._cek_versi_library()
        try:
            self.model = joblib.load(model_path)   # hanya muat file dari sumber tepercaya
        except Exception as e:                      # pickle rusak, versi library tidak cocok, dsb.
            raise ArtifactTidakValid(f"File model tidak bisa dimuat ({type(e).__name__}: {e}).") from e
        self.model_path: Path = model_path
        self.fitur: list[str] = self.metadata.get("fitur", FITUR_MODEL)
        self._cek_struktur(label)
        self.ambang_batas: float = self.metadata.get("ambang_dekat_batas", DEFAULT_AMBANG_DEKAT_BATAS)
        self.rentang: dict[str, dict[str, float]] = dict(rentang) if rentang is not None else self.metadata.get("rentang_data_latih", {})
        self.versi_model: str = versi or self.metadata.get("versi", "tidak diketahui")

    def _cek_struktur(self, label: Mapping[Any, str] | None) -> None:
        """Model harus pipeline prep+kmeans dengan 3 fitur RFM, dan label harus tepat satu per cluster."""
        langkah = getattr(self.model, "named_steps", {})
        if "prep" not in langkah or "kmeans" not in langkah:
            raise ArtifactTidakValid("Isi file bukan pipeline model CustomerIQ (butuh langkah 'prep' dan 'kmeans').")
        if self.fitur != FITUR_MODEL:
            raise ArtifactTidakValid(f"Fitur model {self.fitur} tidak sama dengan {FITUR_MODEL}.")
        km = langkah["kmeans"]
        pusat = getattr(km, "cluster_centers_", None)
        if pusat is None or pusat.shape != (km.n_clusters, len(FITUR_MODEL)):
            raise ArtifactTidakValid("Model K-Means belum terlatih atau jumlah fiturnya tidak cocok.")
        self.n_cluster: int = int(km.n_clusters)
        if self.metadata.get("n_clusters", self.n_cluster) != self.n_cluster:
            raise ArtifactTidakValid(f"Metadata mencatat {self.metadata['n_clusters']} cluster, model berisi {self.n_cluster}.")
        sumber = label if label is not None else self.metadata.get("label_cluster", {})
        self.label: dict[int, str] = {int(k): v for k, v in sumber.items()}
        if sorted(self.label) != list(range(self.n_cluster)) or len(set(self.label.values())) != self.n_cluster:
            raise ArtifactTidakValid(f"Label cluster {sorted(self.label.items())} tidak cocok dengan {self.n_cluster} cluster model "
                                     "(harus satu nama unik untuk tiap cluster).")

    # ------------------------------------------------------------ dari run
    @classmethod
    def dari_run(cls, run: Mapping[str, Any], rentang: Mapping[str, Mapping[str, float]] | None = None,
                 root: Path | str = ROOT_DIR, root_bawaan: Path | str | None = None) -> "PredictionService":
        """Muat model milik satu run (hasil database.ambil_run) dan pastikan itu model run tersebut.

        - run terlatih  : wajib models/model_kmeans.pkl beserta model_metadata.json.
        - run custom    : wajib file model_path run itu sendiri (bukan model terlatih), dengan metadata di sebelahnya.
        - path dari database tidak dipercaya: harus berada di dalam folder models/ (mencegah memuat file sembarang).
        - root dipakai untuk model custom; root_bawaan untuk model terlatih bawaan. Bila root_bawaan kosong, keduanya
          memakai root (perilaku lama). Dipisah agar produksi bisa menaruh model custom di volume persisten sementara
          model bawaan tetap dibaca dari repositori.
        - label cluster dari run harus sama dengan metadata model; bila beda, ditolak, bukan ditimpa diam-diam.
        """
        root = Path(root)
        root_bawaan = Path(root_bawaan) if root_bawaan is not None else root
        rid, mode = run.get("run_id"), run.get("mode")
        if mode not in ("pretrained", "custom"):
            raise ArtifactTidakValid(f"Run {rid} memiliki mode tidak dikenal: {mode!r}.")
        rel = str(run.get("model_path") or "").replace("\\", "/")
        if not rel:
            raise ArtifactTidakValid(f"Run {rid} tidak mencatat lokasi model, jadi modelnya tidak bisa dimuat.")

        folder_bawaan = (root_bawaan / "models").resolve()
        folder_custom = (root / "models").resolve()
        folder = folder_bawaan if mode == "pretrained" else folder_custom
        path = ((root_bawaan if mode == "pretrained" else root) / rel).resolve()
        if not path.is_relative_to(folder):
            raise ArtifactTidakValid(f"Run {rid}: lokasi model {rel!r} berada di luar folder models/ dan ditolak.")
        bawaan = folder_bawaan / DEFAULT_MODEL_PATH.name
        if mode == "pretrained":
            if path != bawaan:
                raise ArtifactTidakValid(f"Run {rid} bermode model terlatih tetapi menunjuk {rel!r}, bukan models/{bawaan.name}.")
            meta_path = folder / DEFAULT_METADATA_PATH.name
        else:
            if path in (bawaan, folder_custom / DEFAULT_MODEL_PATH.name):
                raise ArtifactTidakValid(f"Run {rid} bermode custom tetapi menunjuk model terlatih bawaan. "
                                         "Model custom tidak boleh diganti model bawaan.")
            meta_path = path.with_suffix(".json")
            if not path.exists():
                raise ArtifactTidakValid(f"File model custom Run {rid} tidak ditemukan: {rel}. File mungkin terhapus atau dipindahkan.")
            if not meta_path.exists():
                raise ArtifactTidakValid(f"Metadata model custom Run {rid} tidak ditemukan: {meta_path.name}.")
        if not path.exists():
            raise ArtifactTidakValid(f"File model Run {rid} tidak ditemukan: {rel}.")

        try:
            svc = cls(path, meta_path, rentang=rentang, versi=run.get("model_versi") or None)
        except FileNotFoundError as e:
            raise ArtifactTidakValid(str(e)) from e
        label_run = {int(k): v for k, v in (run.get("label") or {}).items()}
        if label_run and label_run != svc.label:
            raise ArtifactTidakValid(f"Label cluster Run {rid} {sorted(label_run.items())} berbeda dari metadata modelnya "
                                     f"{sorted(svc.label.items())}. Model dan run tidak konsisten.")
        if svc.model_path.resolve() != path:         # pengaman terakhir: yang dimuat benar-benar file run ini
            raise ArtifactTidakValid(f"Model yang dimuat untuk Run {rid} bukan {rel}.")
        return svc

    # ------------------------------------------------------------------ util
    def _cek_versi_library(self) -> None:
        import sklearn
        dilatih = self.metadata.get("versi_library", {}).get("scikit-learn")
        if dilatih and sklearn.__version__ != dilatih:
            warnings.warn(f"scikit-learn saat ini {sklearn.__version__}, model dilatih dengan {dilatih}. "
                          "Samakan versi lewat requirements.txt agar hasil konsisten.", RuntimeWarning)

    @staticmethod
    def _angka(nilai: Any, nama: str) -> float:
        if isinstance(nilai, bool) or nilai is None:
            raise InputTidakValid(f"{nama} harus berupa angka, bukan {nilai!r}")
        try:
            x = float(nilai)
        except (TypeError, ValueError):
            raise InputTidakValid(f"{nama} harus berupa angka, bukan {nilai!r}") from None
        if not math.isfinite(x):
            raise InputTidakValid(f"{nama} harus angka berhingga, bukan {nilai!r}")
        return x

    def _validasi(self, recency: Any, frequency: Any, monetary: Any) -> tuple[float, float, float]:
        r = self._angka(recency, "Recency")
        f = self._angka(frequency, "Frequency")
        m = self._angka(monetary, "Monetary")
        if r < 0:
            raise InputTidakValid("Recency tidak boleh negatif (jumlah hari sejak transaksi terakhir).")
        if f < 1:
            raise InputTidakValid("Frequency minimal 1 (pelanggan harus punya setidaknya satu transaksi).")
        if m <= 0:
            raise InputTidakValid("Monetary harus lebih dari 0.")
        return r, f, m

    def _peringatan(self, nilai: Iterable[float]) -> list[str]:
        out = []
        for nama, x in zip(self.fitur, nilai):
            if nama not in self.rentang:
                continue
            lo, hi = self.rentang[nama]["min"], self.rentang[nama]["max"]
            if x < lo or x > hi:
                out.append(f"{nama}={x:g} di luar rentang data latih ({lo:g} sampai {hi:g}); prediksi kurang andal.")
        return out

    # ------------------------------------------------------------- prediksi
    def predict_one(self, recency: float, frequency: float, monetary: float) -> dict[str, Any]:
        return self._prediksi([self._validasi(recency, frequency, monetary)])[0]

    def predict_batch(self, records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        baris = []
        for i, rec in enumerate(records):
            try:
                baris.append(self._validasi(*(rec[f] for f in self.fitur)))
            except KeyError as e:
                raise InputTidakValid(f"Data ke-{i}: kolom {e.args[0]} tidak ada") from None
            except InputTidakValid as e:
                raise InputTidakValid(f"Data ke-{i}: {e}") from None
        return self._prediksi(baris) if baris else []

    def _prediksi(self, baris: list[tuple[float, float, float]]) -> list[dict[str, Any]]:
        X = np.asarray(baris, dtype=float)
        ruang = self.model.named_steps["prep"].transform(X)
        jarak = self.model.named_steps["kmeans"].transform(ruang)    # jarak ke tiap centroid
        urut = np.sort(jarak, axis=1)
        cluster = jarak.argmin(axis=1)
        rasio = urut[:, 0] / np.where(urut[:, 1] == 0, 1, urut[:, 1])
        return [{
            "cluster": int(c),
            "segmen": self.label[int(c)],
            "dekat_batas": bool(r >= self.ambang_batas),   # hampir sama dekat ke centroid kedua
            "rasio_jarak": round(float(r), 3),
            "peringatan": self._peringatan(x),
            "versi_model": self.versi_model,
        } for c, r, x in zip(cluster, rasio, X)]


if __name__ == "__main__":      # uji cepat: python backend/app/services/prediction_service.py
    svc = PredictionService()
    print(svc.predict_one(recency=5, frequency=12, monetary=5000))
    print(svc.predict_one(recency=200, frequency=1, monetary=150))
