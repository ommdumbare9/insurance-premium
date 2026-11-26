# Insurance Premium Prediction API 🚧

> **Status: work in progress.** Core ML pipeline is working; the API is still being built.

Predicts a customer's **insurance premium category (Low / Medium / High)** using a scikit-learn pipeline, to be served as a REST API with FastAPI.

**Stack:** Python · Pandas · Scikit-learn · FastAPI

## Progress

- [x] Dataset (synthetic generator in `src/generate_data.py`)
- [x] Exploratory data analysis (`src/eda.py`)
- [x] Feature engineering: BMI, age group, lifestyle risk, city tier
- [x] Baseline models (Logistic Regression, Random Forest) with cross-validation
- [x] Basic FastAPI app with a `/predict` endpoint
- [ ] Add Gradient Boosting + hyperparameter tuning
- [ ] Pydantic input validation and error handling
- [ ] `/health` and `/model-info` endpoints
- [ ] Unit tests (pytest)
- [ ] Dockerfile
- [ ] CI with GitHub Actions
- [ ] Deployment (Render / Railway)

## Project structure

```
├── app/main.py            # FastAPI app (basic)
├── src/
│   ├── config.py
│   ├── features.py        # Feature engineering
│   ├── generate_data.py   # Synthetic data
│   ├── eda.py             # EDA plots
│   └── train.py           # Model training
├── data/insurance.csv
├── models/
└── reports/figures/
```

## Run locally

```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.eda
python -m src.train
uvicorn app.main:app --reload
```

Docs at http://127.0.0.1:8000/docs

Example request body for `/predict`:

```json
{"age": 35, "weight": 72.5, "height": 1.75, "income_lpa": 12.5,
 "smoker": false, "city": "Pune", "occupation": "private_job"}
```

## Notes

Data is synthetic, so metrics only demonstrate that the pipeline works.
