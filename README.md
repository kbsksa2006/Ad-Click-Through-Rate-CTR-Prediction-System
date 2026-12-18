# Ad Click-Through Rate (CTR) Prediction System

A portfolio-ready reference implementation of an advertising CTR prediction pipeline using **PyTorch DeepFM**, validation-based **temperature scaling**, a lightweight **auction-style ranking layer**, **FastAPI**, **MLflow**, and **Docker**.

> This is an educational prototype trained on generated sample data. It is not a production ad exchange and should not be used to make real advertising or financial decisions.

## Architecture

1. **Synthetic / replaceable data pipeline** – creates sample user-ad interaction features for a reproducible demo.
2. **DeepFM model** – combines a linear component, pairwise factorization-machine interactions, and a deep neural network.
3. **Probability calibration** – fits a temperature parameter on validation logits to improve probability reliability.
4. **Evaluation** – reports ROC-AUC, log loss, and Brier score, including a raw-vs-calibrated Brier comparison.
5. **Serving API** – exposes `/predict`, `/rank`, and `/health`.
6. **Auction-style ranking** – ranks candidate ads by calibrated CTR × bid × quality score.
7. **Experiment tracking** – logs parameters, metrics, and model artifact to MLflow when installed.

## Project structure

```text
ad_ctr_prediction_system/
├── app/
│   ├── api.py
│   ├── calibration.py
│   ├── data.py
│   ├── model.py
│   ├── ranking.py
│   └── schemas.py
├── artifacts/
├── scripts/
│   └── train.py
├── tests/
│   └── test_ranking.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Run locally

Python 3.10 or 3.11 is recommended. Install the dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Train the model and create local artifacts:

```bash
python scripts/train.py
```

Start the API:

```bash
uvicorn app.api:app --reload
```

Open interactive API docs at `http://127.0.0.1:8000/docs`.

## Example: predict CTR

Send a POST request to `/predict`:

```json
{
  "features": [32, 0.75, 2, 0.8, 1, 0.5, 0.86, 1]
}
```

The feature order is:

| Index | Feature | Meaning |
|---:|---|---|
| 1 | `user_age` | User age |
| 2 | `user_activity` | Normalized activity score |
| 3 | `ad_position` | Ad position (1–5) |
| 4 | `ad_quality` | Ad quality feature (0–1) |
| 5 | `device_mobile` | 1 for mobile, otherwise 0 |
| 6 | `hour_sin` | Sine encoding of hour |
| 7 | `hour_cos` | Cosine encoding of hour |
| 8 | `category_match` | 1 when user and ad categories match |

Example with curl:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[32,0.75,2,0.8,1,0.5,0.86,1]}'
```

## Example: rank ads

```json
{
  "top_k": 2,
  "ads": [
    {
      "ad_id": "ad_A",
      "features": [32, 0.75, 2, 0.8, 1, 0.5, 0.86, 1],
      "bid": 1.4,
      "quality_score": 0.95
    },
    {
      "ad_id": "ad_B",
      "features": [27, 0.4, 1, 0.6, 0, 0.2, 0.98, 0],
      "bid": 2.0,
      "quality_score": 0.8
    }
  ]
}
```

Send the JSON to `POST /rank`. The returned list includes predicted CTR, bid, quality score, auction score, and rank.

## MLflow

The training script logs a run to the `ad-ctr-prediction` experiment if MLflow is installed. To open the local UI:

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

## Docker

```bash
docker compose up --build
```

The image trains the demo model during build and serves the API on port `8000`.

## Tests

```bash
pytest -q
```

## Production improvements

For a real deployment, replace the synthetic generator with privacy-reviewed impression/click logs; use time-based train/validation/test splits; prevent target leakage; encode categorical IDs with embedding vocabularies; monitor drift and calibration by segment; add feature-store and model-registry integration; secure the API; and evaluate ranking with business metrics and online experiments. The auction formula here is deliberately simplified and is not equivalent to Google Ads or Meta's ranking systems.
