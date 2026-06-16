# 🏠 Airbnb Price Intelligence Dashboard

An interactive Streamlit dashboard for exploring Airbnb listing prices and generating model-based price estimates. Built with a Gradient Boosting Regressor trained on the New York City Airbnb dataset.

---

## How it works

1. The NYC Airbnb dataset is loaded and feature-engineered (distance to city centre, days since last review, host listing bucket, log-price target)
2. A Gradient Boosting Regressor is trained on the processed data on first run and cached in memory
3. The dashboard serves four interactive tabs — market exploration, a what-if price estimator, model diagnostics, and feature driver analysis
4. All filters (neighbourhood, room type, price range) update every tab in real time via Streamlit's sidebar

---

## Tech stack

| Layer | Technology |
|---|---|
| Data processing | Python, pandas, NumPy |
| ML pipeline | scikit-learn (Gradient Boosting, ColumnTransformer, Pipeline) |
| Dashboard | Streamlit |
| Visualisations | Plotly |

---

## Project structure

```
airbnb-price-intelligence/
├── app/
│   └── app.py              # Main Streamlit application
├── app/data/               # Place dataSP23.csv here (git-ignored)
├── assets/                 # Screenshots and other static assets
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting started

### Prerequisites

- Python 3.9+
- The NYC Airbnb dataset CSV (see [Dataset](#dataset) section below)

### 1. Clone the repository

```bash
git clone https://github.com/SuryaPrakash-24/airbnb-price-intelligence.git
cd airbnb-price-intelligence
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Place `dataSP23.csv` inside `app/` (alongside `app.py`):

```
app/
├── app.py
└── dataSP23.csv     ← place it here
```

> The CSV must contain at minimum: `neighbourhood_group`, `neighbourhood`, `latitude`, `longitude`, `room_type`, `price`, `minimum_nights`, `number_of_reviews`, `last_review`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`

### 4. Run the dashboard

```bash
cd app
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

The model trains on first load (~30–60 seconds) and is cached for the session — subsequent interactions are instant.

---

## Dashboard tabs

| Tab | What it shows |
|---|---|
| 📊 Market Overview | Portfolio stats, listing map, price distributions by neighbourhood and room type, top neighbourhoods by median price |
| 💰 Price Estimator | What-if input form to estimate a listing's price; shows estimate vs comparable listings and flags over/underpricing |
| 🎯 Model Performance | Test-set RMSE, MAE, R², actual vs predicted scatter, residual distributions by room type and neighbourhood group |
| 🔍 Feature Drivers | Permutation importance chart, distance-to-centre vs price, availability vs review recency, host listing bucket analysis |

---

## Dataset

This project was built using the **NYC Airbnb Open Data** dataset (`dataSP23.csv`).

You can source a compatible dataset from [Inside Airbnb](http://insideairbnb.com/get-the-data/) or [Kaggle — New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).

---

## Roadmap

- [ ] Deploy to Streamlit Community Cloud
- [ ] Swap to an ensemble/stacking model for improved accuracy
- [ ] Add year-over-year price trend analysis
- [ ] Support other cities (London, Toronto, Mumbai)
- [ ] Add host-level profiling view

---

## License

MIT
