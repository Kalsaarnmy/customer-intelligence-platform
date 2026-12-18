🇬🇧 **English** · 🇮🇩 [Bahasa Indonesia](DEPLOY_RAILWAY.md)

# Deploying CustomerIQ to Railway

The deployed repository folder must contain `app.py` and `requirements.txt` at its root (the `CustomerIQ/` folder).
If your repository is one level above it, set **Settings → Root Directory** of the service to `CustomerIQ`.

## 1. Service

| Setting | Value |
|---|---|
| Builder | Railpack (default). Python 3.12 is read from `.python-version`; dependencies from `requirements.txt` |
| Start Command (Settings → Deploy) | `streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true` |
| Healthcheck Path (optional) | `/_stcore/health` |
| Replicas | **1**. Railway volumes cannot be used with replicas, and SQLite needs a single writer process |

The start command is set in the dashboard, not in `railway.json`: Railway has marked Config as Code as deprecated.

## 2. Environment variables

| Variable | Value | Required |
|---|---|---|
| `CUSTOMERIQ_DATA_DIR` | `/data` (exactly the same as the volume mount path) | Yes |
| `RAILWAY_RUN_UID` | `0` | Only if the service runs as a non-root user and you see a write-permission error |

`PORT` and `RAILWAY_VOLUME_MOUNT_PATH` are set automatically by Railway. The app needs no secrets.

## 3. Volume

1. Create a volume and attach it to this service, mount path `/data`.
2. Set `CUSTOMERIQ_DATA_DIR=/data`, then deploy.

Volume contents once in use:

```
/data/customeriq.db        SQLite database (run history, customers, transactions)
/data/models/custom/       custom models: model_custom_<timestamp>.pkl and .json
/data/uploads/             prepared but not used yet (uploaded CSVs are processed in memory only)
```

The built-in pretrained model and the notebook seed data are read from the repository, not from the volume.
If `CUSTOMERIQ_DATA_DIR` is set but the service has no volume (or the path differs), the app **stops with a message explaining why**
and does not write to the temporary filesystem, because anything stored there is lost on every deploy.

## 4. Verify after deploying

1. Open the service URL: the Overview page shows Run 1 (the pretrained Online Retail model).
2. Data Upload: upload a small CSV, train a custom model, save it.
3. Redeploy the service. The run is still there, and its custom model can be selected on the Prediction page.

## 5. Capacity (measured locally with the full Online Retail dataset)

- One run that stores per-row transactions: about 48 MB in the database. Turn off "Simpan transaksi per baris" (save per-row transactions) if you don't need it.
- Processing a dataset that size uses about 1.1 GB of peak memory.
- "Hapus run" (delete run) removes database rows only and never deletes model files, so old files stay on the volume.

## 6. Moving local data to the volume (optional)

Copy `database/customeriq.db` to `/data/customeriq.db` and the contents of `models/custom/` to `/data/models/custom/`
(`railway volume files upload`). Model paths in the database are relative, so nothing needs editing. Not tested on Railway yet.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| "Penyimpanan belum siap" (storage not ready) page | Volume not attached, mount path differs from `CUSTOMERIQ_DATA_DIR`, or write permission (`RAILWAY_RUN_UID=0`) |
| Build fails installing packages | Make sure Python 3.12 is used (check the build log). Versions in `requirements.txt` are pinned to match the model |
| App can't be reached | The start command must include `--server.address=0.0.0.0` and `--server.port=${PORT:-8501}` |
