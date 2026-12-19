<div align="center">

🇬🇧 [English](README.en.md) · 🇮🇩 **Bahasa Indonesia**

# CustomerIQ

**Dashboard intelijen & segmentasi pelanggan berbasis RFM dan K-Means**

Ubah data transaksi mentah menjadi segmen pelanggan yang bisa ditindaklanjuti, lengkap dengan profil, evaluasi model, dan prediksi segmen untuk pelanggan baru.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/tests-104%20passed-2EA44F)
![Deploy](https://img.shields.io/badge/deploy-Railway-0B0D0E?logo=railway&logoColor=white)

</div>

<p align="center">
  <img src="docs/screenshots/01-overview.jpg" alt="Dashboard Overview CustomerIQ" width="100%">
</p>

---

## Daftar Isi

- [Tentang Proyek](#tentang-proyek)
- [Fitur Utama](#fitur-utama)
- [Tampilan Dashboard](#tampilan-dashboard)
- [Hasil Segmentasi](#hasil-segmentasi)
- [Cara Kerja](#cara-kerja)
- [Teknologi](#teknologi)
- [Menjalankan Secara Lokal](#menjalankan-secara-lokal)
- [Format Dataset](#format-dataset)
- [Penyimpanan Data](#penyimpanan-data)
- [Deployment ke Railway](#deployment-ke-railway)
- [Pengujian](#pengujian)
- [Struktur Proyek](#struktur-proyek)
- [Catatan & Batasan](#catatan--batasan)

---

## Tentang Proyek

Tidak semua pelanggan bernilai sama. **CustomerIQ** membantu tim bisnis menjawab pertanyaan: *siapa pelanggan terbaik kita, siapa yang mulai menjauh, dan siapa yang layak didorong untuk belanja lagi?*

Aplikasi ini menghitung **RFM** (*Recency*, *Frequency*, *Monetary*) dari data transaksi, lalu mengelompokkan pelanggan dengan **K-Means** menjadi segmen yang mudah dipahami. Model awal dilatih pada dataset [Online Retail (Kaggle)](https://www.kaggle.com/datasets/tunguz/online-retail), dan pengguna bisa mengunggah data sendiri untuk memakai model bawaan atau melatih model custom.

## Fitur Utama

| | Fitur | Keterangan |
|---|---|---|
| 📊 | **Overview** | Ringkasan KPI, distribusi pelanggan per segmen, kontribusi pendapatan, ringkasan RFM, dan tren pendapatan bulanan |
| 🧩 | **Segmentation** | Perbandingan cluster (rata-rata / median), scatter plot interaktif dengan skala log, kontribusi moneter, dan evaluasi pemilihan K |
| 🔍 | **Customer Analysis** | Pelanggan teratas, kontribusi segmen, distribusi frekuensi dan recency, serta riwayat invoice per pelanggan |
| 🎯 | **Prediction** | Masukkan nilai R, F, M → dapatkan segmen, jarak ke pusat cluster, peringatan di luar rentang data latih, dan saran strategi |
| 📤 | **Data Upload** | Unggah CSV, audit kualitas data, pembersihan otomatis, RFM, lalu segmentasi dengan model bawaan **atau** latih model custom (K = 2–8) |
| 🗂️ | **Riwayat Run** | Setiap hasil disimpan sebagai *run* di SQLite. Run lama tidak pernah tertimpa dan bisa dipilih kembali sebagai dataset aktif |
| ⬇️ | **Export CSV** | Unduh tabel pelanggan dan ringkasan segmen per run |
| 🧪 | **Model Custom** | Artifact model disimpan terpisah, diverifikasi dengan SHA-256, dan model yang dipilih tidak pernah diganti diam-diam dengan model lain |

## Tampilan Dashboard

### Overview
Ringkasan seluruh basis pelanggan dalam satu layar.

![Overview](docs/screenshots/01-overview.jpg)

### Segmentation
Bandingkan perilaku tiap cluster pada Recency, Frequency, dan Monetary. Tiap panel punya skala sendiri karena rentang nilainya sangat berbeda.

![Segmentation](docs/screenshots/02-segmentation.jpg)

### Customer Analysis
Lihat siapa pelanggan paling bernilai, dan seberapa timpang kontribusi pendapatan antar segmen.

![Customer Analysis](docs/screenshots/03-customer-analysis.jpg)

### Prediction
Tentukan segmen satu pelanggan dari nilai RFM-nya, lengkap dengan karakteristik segmen dan strategi yang bisa dipertimbangkan.

![Prediction](docs/screenshots/04-prediction.jpg)

### Data Upload
Unggah dataset, periksa kualitasnya, proses, dan simpan sebagai run baru. Riwayat run tampil di bagian bawah.

![Data Upload](docs/screenshots/05-data-upload.jpg)

## Hasil Segmentasi

Model terlatih bawaan (K = 4) pada **4.324 pelanggan** Online Retail:

| Segmen | Pelanggan | % Pelanggan | Recency (median) | Frequency (median) | Monetary (median) | % Pendapatan |
|---|---:|---:|---:|---:|---:|---:|
| 👑 **VIP** | 705 | 16,3% | 9 hari | 10× | £3.618 | **64,6%** |
| 💜 **Setia** | 1.163 | 26,9% | 54 hari | 4× | £1.332 | 23,5% |
| 🌱 **Pemula aktif** | 875 | 20,2% | 19 hari | 2× | £448 | 5,5% |
| 💤 **Tidak aktif** | 1.581 | 36,6% | 183 hari | 1× | £290 | 6,5% |

> **Temuan utama:** 16% pelanggan (VIP) menyumbang hampir dua pertiga pendapatan, sementara 37% pelanggan sudah lama tidak aktif.

**Kualitas model** (validasi pada data latih): silhouette **0,337**, Davies-Bouldin **1,015**, Calinski-Harabasz **3.352,8**, stabilitas (ARI) **0,924**, dan cluster terkecil 16,3% dari data. K = 3 dan K = 4 hampir sama pada metrik matematis; K = 4 dipilih karena memisahkan pelanggan yang baru belanja dari pelanggan yang mulai menjauh, dua kelompok yang butuh tindakan berbeda.

## Cara Kerja

```mermaid
flowchart LR
    A["CSV transaksi"] --> B["Validasi & audit kualitas"]
    B --> C["Pembersihan duplikat, pembatalan, kode non-produk"]
    C --> D["Hitung RFM per pelanggan"]
    D --> E{"Mode"}
    E -->|Model terlatih| F["Tetapkan cluster dengan model bawaan"]
    E -->|Model custom| G["Latih K-Means log1p + StandardScaler"]
    F --> H[("SQLite riwayat run")]
    G --> H
    G --> I[("Artifact model .pkl + .json")]
    H --> J["Dashboard Overview · Segmentation · Customer Analysis"]
    I --> K["Prediction"]
    H --> K
```

**Pipeline model:** nilai RFM → `log1p` → `StandardScaler` → `KMeans`. Preprocessing berada di dalam pipeline model, jadi input prediksi selalu berupa nilai RFM asli (belum di-log atau di-scale).

**Arsitektur aplikasi:**

```mermaid
flowchart TB
    subgraph UI["Streamlit (app.py + pages/)"]
        P1["Overview"] --- P2["Segmentation"] --- P3["Customer Analysis"] --- P4["Prediction"] --- P5["Data Upload"]
    end
    subgraph Core["components/"]
        PIPE["pipeline.py RFM & segmentasi"]
        DB["database.py SQLite"]
        MR["model_run.py pilih & verifikasi model"]
        CFG["config.py lokasi penyimpanan"]
    end
    subgraph Svc["backend/app/services/"]
        PS["prediction_service.py"]
    end
    UI --> Core
    MR --> PS
    DB --> CFG
    MR --> CFG
    CFG --> VOL[("CUSTOMERIQ_DATA_DIR (volume persisten)")]
    PS --> BUN[("models/model_kmeans.pkl (di repositori)")]
```

## Teknologi

| Lapisan | Teknologi |
|---|---|
| Antarmuka | Streamlit, Plotly |
| Analitik & ML | pandas, NumPy, scikit-learn (K-Means), joblib |
| Penyimpanan | SQLite, artifact model `.pkl` + metadata `.json` |
| Pengujian | pytest, Streamlit `AppTest` |
| Deployment | Railway (Railpack) + volume persisten |

## Menjalankan Secara Lokal

Butuh **Python 3.12** (versi saat model dilatih).

```bash
git clone https://github.com/Kalsaarnmy/customer-intelligence-platform.git
cd CustomerIQ

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements-dev.txt     # requirements.txt = hanya dependensi runtime
streamlit run app.py
```

Buka `http://localhost:8501`. Saat pertama dijalankan, database dibuat otomatis dan diisi *Run 1* dari hasil notebook, jadi dashboard langsung terisi.

> Versi di `requirements.txt` sengaja dikunci. File model `.pkl` bergantung pada versi scikit-learn, jadi jangan diubah tanpa melatih ulang model.

## Format Dataset

CSV transaksi retail dengan satu baris per item (seperti Online Retail).

| | Kolom |
|---|---|
| **Wajib** | `InvoiceNo`, `StockCode`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID` |
| **Opsional** | `Description`, `Country` |

- Invoice berawalan `C` dianggap pembatalan dan dibuang bersama pembelian pasangannya.
- Tanggal dibaca dalam format Online Retail (`12/1/10 8:26`) atau `YYYY-MM-DD`.
- Mata uang diasumsikan sama dengan data latih (GBP).
- Dataset asli (`data/Online_Retail.csv`, 44 MB) tidak ikut Git. Unduh dari Kaggle bila ingin memproses ulang data lengkap.

## Penyimpanan Data

Lokasi penyimpanan ditentukan oleh variabel `CUSTOMERIQ_DATA_DIR`.

| Mode | Database | Model custom |
|---|---|---|
| **Lokal** (variabel tidak diatur) | `database/customeriq.db` | `models/custom/` |
| **Produksi** (`CUSTOMERIQ_DATA_DIR=/data`) | `/data/customeriq.db` | `/data/models/custom/` |

Model terlatih bawaan (`models/model_kmeans.pkl`) selalu dibaca dari repositori dan tidak pernah disalin atau ditimpa. Folder dibuat otomatis, dan aplikasi menampilkan pesan yang jelas bila folder tidak ada atau tidak bisa ditulis.

## Deployment ke Railway

```bash
# Start command (Service → Settings → Deploy)
streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true
```

1. Hubungkan repositori ke service Railway (Railpack membaca `.python-version` dan `requirements.txt`).
2. Tambahkan volume dengan mount path `/data`.
3. Atur variabel `CUSTOMERIQ_DATA_DIR=/data`.
4. Jalankan **satu replika saja** (volume dan SQLite membutuhkan satu proses penulis).

Langkah lengkap, kapasitas, dan pemecahan masalah ada di [`DEPLOY_RAILWAY.md`](DEPLOY_RAILWAY.md).

> ⚠️ Aplikasi belum memiliki autentikasi. Untuk data pelanggan nyata, jalankan di belakang lapisan akses (atau deployment privat) sebelum dibuka ke publik.

## Pengujian

```bash
pytest tests -q
```

104 tes mencakup validasi prediksi, integritas dan verifikasi artifact model, ekspor CSV, halaman Streamlit, konfigurasi path lokal vs produksi, persistensi database, dan alur simpan model custom end-to-end. Seluruh tes memakai folder sementara, jadi database dan model asli tidak tersentuh.

## Struktur Proyek

```
CustomerIQ/
├── app.py                      entry point + navigasi
├── pages/                      5 halaman Streamlit
│   ├── 1_Overview.py
│   ├── 2_Segmentation.py
│   ├── 3_Customer_Analysis.py
│   ├── 4_Prediction.py
│   └── 5_Data_Upload.py
├── components/
│   ├── config.py               lokasi penyimpanan (lokal / produksi)
│   ├── pipeline.py             validasi CSV, pembersihan, RFM, segmentasi
│   ├── database.py             skema dan akses SQLite
│   ├── model_run.py            memilih dan memverifikasi model tiap run
│   ├── charts.py · metrics.py · layout.py · styles.py · export.py
├── backend/app/services/
│   └── prediction_service.py   memuat model dan menetapkan segmen
├── models/                     model_kmeans.pkl + model_metadata.json
├── analisis/notebooks/         notebook analisis dan pelatihan model
├── docs/screenshots/           tangkapan layar dashboard
├── tests/                      pytest
├── requirements.txt            dependensi runtime
├── requirements-dev.txt        + notebook dan pengujian
├── DEPLOY_RAILWAY.md           panduan deployment (Indonesia)
└── DEPLOY_RAILWAY.en.md        panduan deployment (Inggris)
```

## Catatan & Batasan

- Segmentasi adalah **clustering**, bukan prediksi churn, pembelian masa depan, atau pendapatan.
- Nama segmen (VIP, Setia, dst.) adalah **label manual** dari profil RFM, bukan keluaran K-Means.
- Recency model bawaan dihitung terhadap tanggal acuan 2011-12-10. Untuk data baru, acuan dihitung otomatis dari transaksi terakhir.
- Model bawaan paling andal untuk data dengan skala dan perilaku serupa dengan data latih. Aplikasi memberi peringatan bila banyak pelanggan berada di luar rentang data latih; gunakan mode custom untuk kasus itu.
- Mengolah dataset Online Retail penuh memakai sekitar 1,1 GB memori puncak, dan satu run yang menyimpan transaksi per baris menambah sekitar 48 MB ke database.


## Author

**Inanda Kalsa** · GitHub: [@Kalsaarnmy](https://github.com/Kalsaarnmy)


## License

Released under the [MIT License](LICENSE).
