🇬🇧 [English](DEPLOY_RAILWAY.en.md) · 🇮🇩 **Bahasa Indonesia**

# Deploy CustomerIQ ke Railway

Folder repositori yang dideploy harus berisi `app.py` dan `requirements.txt` di akarnya (folder `CustomerIQ/`).
Bila repositori Anda satu tingkat di atasnya, isi **Settings → Root Directory** service dengan `CustomerIQ`.

## 1. Service

| Pengaturan | Nilai |
|---|---|
| Builder | Railpack (bawaan). Python 3.12 dibaca dari `.python-version`; dependensi dari `requirements.txt` |
| Start Command (Settings → Deploy) | `streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true` |
| Healthcheck Path (opsional) | `/_stcore/health` |
| Replicas | **1**. Volume Railway tidak bisa dipakai dengan replika, dan SQLite butuh satu proses penulis |

Start command diatur di dashboard, bukan di `railway.json`: Config as Code sudah ditandai deprecated oleh Railway.

## 2. Variabel lingkungan

| Variabel | Nilai | Wajib |
|---|---|---|
| `CUSTOMERIQ_DATA_DIR` | `/data` (sama persis dengan mount path volume) | Ya |
| `RAILWAY_RUN_UID` | `0` | Hanya bila service berjalan sebagai user non-root dan muncul error izin tulis |

`PORT` dan `RAILWAY_VOLUME_MOUNT_PATH` diisi otomatis oleh Railway. Aplikasi tidak butuh secret apa pun.

## 3. Volume

1. Buat volume dan sambungkan ke service ini, mount path `/data`.
2. Isi `CUSTOMERIQ_DATA_DIR=/data`, lalu deploy.

Isi volume setelah dipakai:

```
/data/customeriq.db        database SQLite (riwayat run, pelanggan, transaksi)
/data/models/custom/       model custom: model_custom_<waktu>.pkl dan .json
/data/uploads/             disiapkan, belum dipakai (unggahan CSV hanya diproses di memori)
```

Model terlatih bawaan dan data awal notebook dibaca dari repositori, bukan dari volume.
Bila `CUSTOMERIQ_DATA_DIR` diatur tetapi service tidak punya volume (atau path-nya berbeda), aplikasi **berhenti dengan pesan
yang menjelaskan sebabnya** dan tidak menulis ke filesystem sementara, karena data di sana hilang setiap deploy.

## 4. Verifikasi setelah deploy

1. Buka URL service: halaman Overview tampil dengan Run 1 (model terlatih Online Retail).
2. Data Upload: unggah CSV kecil, latih model custom, simpan.
3. Redeploy service. Run tadi masih ada, dan di halaman Prediction model custom-nya bisa dipilih.

## 5. Kapasitas (diukur lokal dengan dataset Online Retail penuh)

- Satu run yang menyimpan transaksi per baris: sekitar 48 MB di database. Matikan "Simpan transaksi per baris" bila tidak perlu.
- Memproses dataset sebesar itu memakai sekitar 1,1 GB memori puncak.
- "Hapus run" menghapus baris database saja, tidak pernah menghapus file model, jadi file lama tetap di volume.

## 6. Memindahkan data lokal ke volume (opsional)

Salin `database/customeriq.db` ke `/data/customeriq.db` dan isi `models/custom/` ke `/data/models/custom/`
(`railway volume files upload`). Path model di database bersifat relatif, jadi tidak perlu diubah. Belum diuji di Railway.

## Pemecahan masalah

| Gejala | Kemungkinan sebab |
|---|---|
| Halaman "Penyimpanan belum siap" | Volume belum tersambung, mount path tidak sama dengan `CUSTOMERIQ_DATA_DIR`, atau izin tulis (`RAILWAY_RUN_UID=0`) |
| Build gagal memasang paket | Pastikan Python 3.12 dipakai (lihat log build). Versi di `requirements.txt` dikunci sesuai model |
| Aplikasi tidak bisa dibuka | Start command harus memuat `--server.address=0.0.0.0` dan `--server.port=${PORT:-8501}` |
