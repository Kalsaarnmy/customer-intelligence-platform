<div align="center">

🇬🇧 **English** · 🇮🇩 [Bahasa Indonesia](README.md)

# CustomerIQ

**Customer intelligence and segmentation dashboard powered by RFM and K-Means**

Turn raw transaction data into actionable customer segments, with profiles, model evaluation, and segment prediction for new customers.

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
  <img src="docs/screenshots/01-overview.jpg" alt="CustomerIQ Overview dashboard" width="100%">
</p>

> **Note:** the application interface is in Indonesian. Segment names appear as *VIP*, *Setia* (Loyal), *Pemula aktif* (Active newcomers) and *Tidak aktif* (Inactive).

---

## Table of Contents

- [About](#about)
- [Key Features](#key-features)
- [Dashboard Tour](#dashboard-tour)
- [Segmentation Results](#segmentation-results)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Running Locally](#running-locally)
- [Dataset Format](#dataset-format)
- [Data Storage](#data-storage)
- [Deploying to Railway](#deploying-to-railway)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Notes & Limitations](#notes--limitations)

---

## About

Not all customers are worth the same. **CustomerIQ** helps business teams answer: *who are our best customers, who is drifting away, and who is worth nudging to buy again?*

The app computes **RFM** (*Recency*, *Frequency*, *Monetary*) from transaction data and groups customers with **K-Means** into segments that are easy to understand. The built-in model was trained on the [Online Retail dataset (Kaggle)](https://www.kaggle.com/datasets/tunguz/online-retail). Users can upload their own data and either apply the built-in model or train a custom one.

## Key Features

| | Feature | Description |
|---|---|---|
| 📊 | **Overview** | KPI summary, customer distribution by segment, revenue contribution, RFM summary, and monthly revenue trend |
| 🧩 | **Segmentation** | Cluster comparison (mean / median), interactive scatter plot with log scale, monetary contribution, and K-selection evaluation |
| 🔍 | **Customer Analysis** | Top customers, segment contribution, frequency and recency distributions, and per-customer invoice history |
| 🎯 | **Prediction** | Enter R, F, M values to get the segment, distance to cluster centers, out-of-range warnings, and suggested strategies |
| 📤 | **Data Upload** | Upload a CSV, audit data quality, auto-clean, compute RFM, then segment with the built-in model **or** train a custom model (K = 2–8) |
| 🗂️ | **Run History** | Every result is stored as a *run* in SQLite. Old runs are never overwritten and can be re-selected as the active dataset |
| ⬇️ | **CSV Export** | Download the customer table and segment summary for any run |
| 🧪 | **Custom Models** | Model artifacts are stored separately and verified with SHA-256. A selected model is never silently replaced by another |

## Dashboard Tour

### Overview
The whole customer base on a single screen.

![Overview](docs/screenshots/01-overview.jpg)

### Segmentation
Compare cluster behavior on Recency, Frequency and Monetary. Each panel has its own scale because the value ranges differ greatly.

![Segmentation](docs/screenshots/02-segmentation.jpg)

### Customer Analysis
See who the most valuable customers are, and how unevenly revenue is spread across segments.

![Customer Analysis](docs/screenshots/03-customer-analysis.jpg)

### Prediction
Find the segment of a single customer from their RFM values, with segment characteristics and strategies to consider.

![Prediction](docs/screenshots/04-prediction.jpg)

### Data Upload
Upload a dataset, check its quality, process it, and save it as a new run. Run history is shown at the bottom.

![Data Upload](docs/screenshots/05-data-upload.jpg)

## Segmentation Results

Built-in model (K = 4) on **4,324 customers** from Online Retail:

| Segment | Customers | % Customers | Recency (median) | Frequency (median) | Monetary (median) | % Revenue |
|---|---:|---:|---:|---:|---:|---:|
| 👑 **VIP** | 705 | 16.3% | 9 days | 10× | £3,618 | **64.6%** |
| 💜 **Setia** (Loyal) | 1,163 | 26.9% | 54 days | 4× | £1,332 | 23.5% |
| 🌱 **Pemula aktif** (Active newcomers) | 875 | 20.2% | 19 days | 2× | £448 | 5.5% |
| 💤 **Tidak aktif** (Inactive) | 1,581 | 36.6% | 183 days | 1× | £290 | 6.5% |

> **Key finding:** 16% of customers (VIP) generate nearly two thirds of revenue, while 37% of customers have been inactive for a long time.

**Model quality** (validated on the training data): silhouette **0.337**, Davies-Bouldin **1.015**, Calinski-Harabasz **3,352.8**, stability (ARI) **0.924**, and the smallest cluster holds 16.3% of the data. K = 3 and K = 4 score almost the same on the math metrics. K = 4 was chosen because it separates customers who have just started buying from those who are drifting away, two groups that need different actions.

## How It Works

```mermaid
flowchart LR
    A["Transaction CSV"] --> B["Validation & quality audit"]
    B --> C["Cleaning duplicates, cancellations, non-product codes"]
    C --> D["Compute RFM per customer"]
    D --> E{"Mode"}
    E -->|Pretrained model| F["Assign clusters with built-in model"]
    E -->|Custom model| G["Train K-Means log1p + StandardScaler"]
    F --> H[("SQLite run history")]
    G --> H
    G --> I[("Model artifact .pkl + .json")]
    H --> J["Dashboard Overview · Segmentation · Customer Analysis"]
    I --> K["Prediction"]
    H --> K
```

**Model pipeline:** RFM values → `log1p` → `StandardScaler` → `KMeans`. Preprocessing lives inside the model pipeline, so prediction input is always raw RFM values (not logged or scaled).

**Application architecture:**

```mermaid
flowchart TB
    subgraph UI["Streamlit (app.py + pages/)"]
        P1["Overview"] --- P2["Segmentation"] --- P3["Customer Analysis"] --- P4["Prediction"] --- P5["Data Upload"]
    end
    subgraph Core["components/"]
        PIPE["pipeline.py RFM & segmentation"]
        DB["database.py SQLite"]
        MR["model_run.py select & verify model"]
        CFG["config.py storage locations"]
    end
    subgraph Svc["backend/app/services/"]
        PS["prediction_service.py"]
    end
    UI --> Core
    MR --> PS
    DB --> CFG
    MR --> CFG
    CFG --> VOL[("CUSTOMERIQ_DATA_DIR (persistent volume)")]
    PS --> BUN[("models/model_kmeans.pkl (in the repository)")]
```

## Tech Stack

| Layer | Technology |
|---|---|
| Interface | Streamlit, Plotly |
| Analytics & ML | pandas, NumPy, scikit-learn (K-Means), joblib |
| Storage | SQLite, model artifacts (`.pkl` + `.json` metadata) |
| Testing | pytest, Streamlit `AppTest` |
| Deployment | Railway (Railpack) + persistent volume |

## Running Locally

Requires **Python 3.12** (the version the model was trained with).

```bash
git clone https://github.com/Kalsaarnmy/customer-intelligence-platform.git
cd CustomerIQ

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements-dev.txt     # requirements.txt = runtime dependencies only
streamlit run app.py
```

Open `http://localhost:8501`. On first launch the database is created automatically and seeded with *Run 1* from the notebook output, so the dashboard is populated immediately.

> Versions in `requirements.txt` are pinned on purpose. The `.pkl` model file depends on the scikit-learn version, so do not change them without retraining the model.

## Dataset Format

A retail transaction CSV with one row per line item (like Online Retail).

| | Columns |
|---|---|
| **Required** | `InvoiceNo`, `StockCode`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID` |
| **Optional** | `Description`, `Country` |

- Invoices starting with `C` are treated as cancellations and removed together with the purchase they cancel.
- Dates are read in Online Retail format (`12/1/10 8:26`) or `YYYY-MM-DD`.
- Currency is assumed to be the same as the training data (GBP).
- The original dataset (`data/Online_Retail.csv`, 44 MB) is not in Git. Download it from Kaggle if you want to reprocess the full data.

## Data Storage

Storage location is controlled by the `CUSTOMERIQ_DATA_DIR` variable.

| Mode | Database | Custom models |
|---|---|---|
| **Local** (variable not set) | `database/customeriq.db` | `models/custom/` |
| **Production** (`CUSTOMERIQ_DATA_DIR=/data`) | `/data/customeriq.db` | `/data/models/custom/` |

The built-in pretrained model (`models/model_kmeans.pkl`) is always read from the repository and is never copied or overwritten. Folders are created automatically, and the app shows a clear message if a folder is missing or not writable.

## Deploying to Railway

```bash
# Start command (Service → Settings → Deploy)
streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true
```

1. Connect the repository to a Railway service (Railpack reads `.python-version` and `requirements.txt`).
2. Add a volume with mount path `/data`.
3. Set the variable `CUSTOMERIQ_DATA_DIR=/data`.
4. Run **a single replica only** (the volume and SQLite need one writer process).

Full steps, capacity numbers and troubleshooting are in [`DEPLOY_RAILWAY.en.md`](DEPLOY_RAILWAY.en.md).

> ⚠️ The app has no authentication yet. For real customer data, run it behind an access layer (or as a private deployment) before exposing it publicly.

## Testing

```bash
pytest tests -q
```

The 104 tests cover prediction validation, model artifact integrity and verification, CSV export, Streamlit pages, local vs production path configuration, database persistence, and the end-to-end custom model save flow. All tests use temporary folders, so the real database and models are never touched.

## Project Structure

```
CustomerIQ/
├── app.py                      entry point + navigation
├── pages/                      5 Streamlit pages
│   ├── 1_Overview.py
│   ├── 2_Segmentation.py
│   ├── 3_Customer_Analysis.py
│   ├── 4_Prediction.py
│   └── 5_Data_Upload.py
├── components/
│   ├── config.py               storage locations (local / production)
│   ├── pipeline.py             CSV validation, cleaning, RFM, segmentation
│   ├── database.py             SQLite schema and access
│   ├── model_run.py            selects and verifies the model of each run
│   ├── charts.py · metrics.py · layout.py · styles.py · export.py
├── backend/app/services/
│   └── prediction_service.py   loads the model and assigns segments
├── models/                     model_kmeans.pkl + model_metadata.json
├── analisis/notebooks/         analysis and model training notebook
├── docs/screenshots/           dashboard screenshots
├── tests/                      pytest
├── requirements.txt            runtime dependencies
├── requirements-dev.txt        + notebook and testing
├── DEPLOY_RAILWAY.md           deployment guide (Indonesian)
└── DEPLOY_RAILWAY.en.md        deployment guide (English)
```

## Notes & Limitations

- Segmentation is **clustering**, not a prediction of churn, future purchases, or revenue.
- Segment names (VIP, Setia, etc.) are **manual labels** derived from the RFM profile, not an output of K-Means.
- The built-in model's recency is computed against the reference date 2011-12-10. For new data, the reference date is derived automatically from the last transaction.
- The built-in model is most reliable for data with a scale and behavior similar to the training data. The app warns when many customers fall outside the training range; use custom mode in that case.
- Processing the full Online Retail dataset uses about 1.1 GB of peak memory, and one run that stores per-row transactions adds about 48 MB to the database.

## Author

**Inanda Kalsa** · GitHub: [@Kalsaarnmy](https://github.com/Kalsaarnmy)


## License

Released under the [MIT License](LICENSE).
