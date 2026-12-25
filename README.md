# Mango FPO AI Decision Support System — V2

An AI/ML-based research prototype for supporting mango
Farmer Producer Organizations (FPOs) in market price
forecasting, revenue scenario analysis and visual
fruit ripeness assessment.

## Live Application

https://mango-fpo-ai-dss-v2-anuj.streamlit.app

## Project Objectives

- Forecast mango market prices across multiple horizons.
- Compare alternative forecasting models.
- Support market selection and revenue scenario analysis.
- Classify mango ripeness using computer vision.
- Screen non-mango images before ripeness classification.
- Provide reproducible experimental evaluation.

## Key Features

- Variety, state, district and market selection.
- 1, 3, 5 and 7-day price forecasts.
- Hybrid forecasting using Linear and Persistence models.
- Historical market price visualization.
- Transport and storage cost scenario analysis.
- Mango image upload and camera capture.
- Five-class mango ripeness classification.
- Mango presence verification.
- Class scores and research observation export.

## System Architecture

```mermaid
flowchart TD
    A[Historical Market Data] --> B[Data Validation]
    B --> C[Feature Engineering]
    C --> D[Hybrid Price Forecasting]
    D --> E[Multi-Horizon Forecasts]
    E --> F[FPO Revenue Scenario Analysis]
    G[Camera or Uploaded Image] --> H[Mango Presence Screening]
    H -->|Accepted| I[MobileNetV3 Ripeness Classification]
    H -->|Not Verified| J[Request New Image]
    I --> K[Predicted Ripeness and Model Scores]
    F --> L[Streamlit Dashboard]
    K --> L
    J --> L
```

The market forecasting and image assessment modules
operate as separate components within the same dashboard.

## Market Forecasting

The V2 hybrid approach combines a Linear forecasting
model with a Persistence baseline through a selection gate.

Forecast horizons: 1, 3, 5 and 7 calendar days.

### Historical Forecast Coverage

| Indicator | Coverage |
|---|---:|
| Market-variety combinations | 181 |
| Markets | 167 |
| Mango varieties | 16 |
| States | 17 |
| Forecast origin | 29 July 2026 |

Coverage refers to the saved V2 forecast snapshot,
not live market availability.

### Holdout Evaluation

MAE in INR per quintal:

| Horizon | Persistence | Hybrid |
|---|---:|---:|
| 1 day | 302.93 | 301.75 |
| 3 days | 407.85 | 402.41 |
| 5 days | 490.99 | 481.60 |
| 7 days | 511.42 | 495.60 |

The Hybrid model achieved lower MAE than Persistence
across the evaluated horizons. The Linear model achieved
lower RMSE, indicating a metric-dependent trade-off.

## Mango Ripeness Classification

The computer vision module classifies mango images
into five categories:

1. Unripe
2. Semi Ripe
3. Fully Ripe
4. Over Ripe
5. Rotten

### Dataset Split

| Split | Images |
|---|---:|
| Training | 1712 |
| Validation | 369 |
| Test | 367 |
| Total | 2448 |

### Held-out Test Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| HSV + Logistic Regression | 84.74% | 85.24% |
| MobileNetV3 | 87.47% | 90.09% |

## Mango Presence Verification

A separate binary screening model evaluates whether
an input image is likely to contain a mango.

The internal held-out test contained 367 mango images
and 28 non-mango images.

The model achieved 100% accuracy on this specific
395-image test set. This result does not establish
perfect real-world detection performance.

Independent field evaluation is required.

## Technology Stack

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- XGBoost
- PyTorch and Torchvision
- MobileNetV3
- Plotly and Matplotlib
- Pillow
- Git and GitHub

## Repository Structure

- `app.py` — Market forecasting dashboard
- `pages/` — Mango quality assessment interface
- `src/v2/` — V2 forecasting pipeline
- `src/v2/vision/` — Computer vision pipeline
- `data/processed/` — Processed market datasets
- `models/` — Saved trained models
- `reports/` — Experimental evaluation outputs
- `docs/` — Supporting documentation

Raw datasets and some generated research artifacts are
maintained separately and are not necessarily included
in the repository.

## Running Locally

Clone the V2 development branch:

```bash
git clone --branch v2-development https://github.com/anujgoyal1769/mango-fpo-ai-dss.git
cd mango-fpo-ai-dss
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The local development environment uses Python 3.14.

## Research Limitations

- Market forecasts use a historical dataset snapshot.
- The application does not provide verified live prices.
- Forecast coverage varies across markets and varieties.
- Forecasts do not guarantee future price movements.
- Ripeness predictions rely on external visual features.
- Image screening may be affected by dataset source bias.
- Independent field testing remains necessary.
- Revenue scenarios exclude several operational costs
  and must not be interpreted as guaranteed profit.
- Image classification cannot certify food safety.

## Future Scope

- Automated market data updates.
- Independent field validation with FPO participants.
- Expanded mango image datasets.
- Calibrated prediction uncertainty.
- Quality-aware supply chain decision support.
- Integration of spoilage and logistics cost models.

## Author

Anuj Goyal

Integrated M.Tech — Artificial Intelligence

VIT Bhopal University

Academic Research Project | 2026–2027
