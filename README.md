# MedPredict AI — End-to-End Medical Insurance Charge Predictor
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Deploy-Render-46E3B7?logo=render&logoColor=black)

An end-to-end machine learning web application that predicts annual medical insurance charges from patient demographics and lifestyle attributes. Built with a modular scikit-learn training pipeline, custom feature engineering, a Flask web app with an interactive UI, Docker containerization, and Render deployment configuration.

> **Live Demo:** [mlproject03.onrender.com](https://mlproject03.onrender.com)  
> **Repository:** [github.com/Santhosh194/MLproject03](https://github.com/Santhosh194/MLproject03)

---

## Project Highlights (For Recruiters & Reviewers)

- **Problem Solved:** Predicts individual annual medical insurance costs (`charges` in USD) to support transparent cost estimation and risk awareness.
- **Data Integrity:** Identified and removed **1,435 exact duplicate rows** (`2,772 → 1,337`) **before** train/test splitting to eliminate data leakage.
- **Zero Training/Serving Skew:** Packaged a custom `FeatureEngineer` scikit-learn transformer inside the saved `preprocessor.pkl` pipeline so raw inputs undergo identical transformations during training and production inference.
- **Systematic Model Selection:** Benchmarked **10 regression algorithms** with 3-fold `GridSearchCV`; **`Random Forest Regressor`** achieved the highest test **R² = 0.8793**.
- **Production-Ready Packaging:** Separated lean inference dependencies (`Docker/requirement_prod.txt`) from EDA/training packages, containerized with `python:3.10-slim` + **Gunicorn**, and configured for **Render**.
- **Interactive Web UI:** Dark/light theme toggle, synced age/BMI sliders, live category bucketing, inline BMI calculator, quick-fill profiles, live risk breakdown, and animated cost-tier results.

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSV (2,772 rows)"] --> B["Data Ingestion\nDeduplicate -> 1,337 rows\n80/20 Split"]
    B --> C["Data Transformation\nFeatureEngineer + ColumnTransformer\n(preprocessor.pkl)"]
    C --> D["Model Trainer\n10 Models + GridSearchCV\n(model.pkl)"]
    D --> E["Flask + Gunicorn API\napp.py"]
    F["Interactive Web UI\nindex.html / home.html / styles.css"] <--> E
    E --> G["Docker Container\nDeployed on Render"]
```

---

## Dataset & Key EDA Insights

- **Source:** `notebook/data/Medical_insurance.csv` (`2,772` raw rows, `7` columns, `0` missing values)
- **After deduplication:** `1,337` unique profiles (`1,069` train / `268` test)
- **Input features:**
  - Numerical: `age`, `bmi`, `children`
  - Categorical: `sex` (`male`, `female`), `smoker` (`yes`, `no`), `region` (`northeast`, `northwest`, `southeast`, `southwest`)
- **Target:** `charges` (annual medical expenses in USD)

**Observations from [EDA_insurance.ipynb](notebook/EDA_insurance.ipynb):**
- `charges` is strongly right-skewed (`min: $1,121.87`, `median: $9,386.16`, `mean: $13,279.12`, `max: $63,770.43`).
- `age` (`18–64`) is fairly uniformly distributed; `bmi` (`15.96–53.13`) is approximately normal with a few high-end outliers.
- **Smoking status combined with `bmi > 30`** is the strongest visual driver of high medical charges.

---

## Feature Engineering & Preprocessing

Implemented in [src/component/data_transformation.py](src/component/data_transformation.py) as a single scikit-learn `Pipeline` saved to `artifacts/preprocessor.pkl`:

1. **Custom `FeatureEngineer` (`BaseEstimator`, `TransformerMixin`):**
   - `age_range`: `young` (`0 < age ≤ 30`), `middle-aged` (`30 < age ≤ 60`), `old` (`> 60`)
   - `bmi_range`: `underweight` (`< 18.5`), `normal` (`18.5–<25.0`), `overweight` (`25.0–<30.0`), `obese` (`≥ 30.0`)
   - Drops raw `age` and `bmi` after binning (matching the `X2` experiment in [Model_traning.ipynb](notebook/Model_traning.ipynb)).
   - Leaves missing values as `NaN` so downstream imputers handle them cleanly.
2. **`ColumnTransformer`:**
   - Numerical (`children`): `SimpleImputer(strategy="median")` → `StandardScaler()`
   - Categorical (`sex`, `smoker`, `region`, `age_range`, `bmi_range`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
3. **Fit discipline:** `fit_transform` is executed strictly on the training set; `transform` is applied to the test set and live user inputs.

Output matrix: **15 transformed features** (training shape `(1069, 16)`, validation shape `(268, 16)` including target).

---

## Model Benchmarking Results

Evaluated via `src/component/model_trainer.py` using 3-fold `GridSearchCV` on the deduplicated 80/20 split (`random_state=42`):

| Rank | Model | Test R² Score | Status |
| :---: | :--- | :---: | :---: |
| 1 | **Random Forest Regressor** | **0.8793** | **Selected & saved (`artifacts/model.pkl`)** |
| 2 | Decision Tree | 0.8788 | Evaluated |
| 3 | AdaBoost Regressor | 0.8769 | Evaluated |
| 4 | CatBoosting Regressor | 0.8745 | Evaluated |
| 5 | XGBRegressor | 0.8744 | Evaluated |
| 6 | Gradient Boosting | 0.8731 | Evaluated |
| 7 | K-Neighbors Regressor | 0.7990 | Evaluated |
| 8 | Lasso | 0.7717 | Evaluated |
| 9 | Linear Regression | 0.7713 | Evaluated |
| 10 | Ridge | 0.7713 | Evaluated |

> Tree-based and ensemble models outperform linear baselines by ~**0.10 R²**, reflecting strong non-linear interactions (especially between `smoker` and `bmi`).

---

## Tech Stack

- **Language:** Python `3.10`
- **ML & Data:** `scikit-learn 1.7.2`, `pandas 2.3.3`, `numpy 2.2.6`, `scipy 1.15.3`, `joblib 1.6.0`, `xgboost 3.2.0`, `catboost 1.2.10`
- **Visualization / EDA:** `matplotlib`, `seaborn`, Jupyter Notebook
- **Web Backend:** `Flask 3.1.3`, `gunicorn 27.0.1`
- **Frontend:** HTML5, CSS3 (custom design system, Dark/Light themes, glassmorphism), Vanilla JavaScript
- **Deployment:** Docker (`python:3.10-slim`), Render Web Service
- **Logging & Errors:** Custom `logging` module (`src/logger.py`) and `CustomException` wrapper (`src/exception.py`)

---

## Project Structure

```text
MLproject03/
├── app.py                          # Flask application & routes ('/', '/predictdata')
├── Docker/
│   ├── Dockerfile                  # Render-ready container definition
│   └── requirement_prod.txt        # Pinned production inference dependencies
├── .dockerignore                   # Keeps build context lean
├── artifacts/
│   ├── data.csv                    # Raw ingested dataset copy
│   ├── train.csv                   # Deduplicated training split (1,069 rows)
│   ├── test.csv                    # Deduplicated test split (268 rows)
│   ├── preprocessor.pkl            # Fitted FeatureEngineer + ColumnTransformer
│   └── model.pkl                   # Best trained Random Forest model
├── notebook/
│   ├── data/Medical_insurance.csv  # Source dataset
│   ├── EDA_insurance.ipynb         # Exploratory data analysis
│   └── Model_traning.ipynb         # Feature engineering & model experiments
├── src/
│   ├── component/
│   │   ├── data_ingestion.py       # Load, deduplicate, split, & CLI pipeline runner
│   │   ├── data_transformation.py  # FeatureEngineer + preprocessing pipeline
│   │   └── model_trainer.py        # 10-model GridSearchCV trainer & selector
│   ├── pipeline/
│   │   ├── predict_pipeline.py     # CustomData & PredictPipeline inference classes
│   │   └── train_pipeline.py       # Reserved for standalone train orchestration
│   ├── exception.py                # Custom exception formatter
│   ├── logger.py                   # File logging configuration
│   └── utils.py                    # Pickle save/load & GridSearchCV evaluator
├── static/
│   └── styles.css                  # Responsive UI stylesheet (Dark/Light themes)
├── templetes/
│   ├── index.html                  # Landing page with interactive profile preview
│   └── home.html                   # Prediction studio & live risk breakdown
├── requirements.txt                # Full development & training dependencies
├── pyproject.toml                  # Project metadata & dependency ranges
└── README.md
```

---

## Run Locally (Windows Command Prompt)

### 1. Clone the repository
```bat
git clone https://github.com/Santhosh194/MLproject03.git
cd MLproject03
```

### 2. Install dependencies
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Re-run the full training pipeline
```bat
python -m src.component.data_ingestion
```
Generates `artifacts/data.csv`, `train.csv`, `test.csv`, `preprocessor.pkl`, and `model.pkl`.

### 4. Start the Flask web app
```bat
python app.py
```
Open `http://localhost:5001` in your browser.

---

## Run With Docker

Build and run from the project root (`.`):

```bat
docker build -f Docker/Dockerfile -t medpredict-ai .
docker run -d -p 10000:10000 --name medpredict medpredict-ai
```

Open `http://localhost:10000`.

Useful commands:
```bat
docker logs -f medpredict
docker stop medpredict
docker rm medpredict
```

---

## Deploy on Render

1. Push the repository (including `artifacts/model.pkl` and `artifacts/preprocessor.pkl`) to GitHub.
2. On [Render](https://dashboard.render.com), click **New +** → **Web Service** and connect `Santhosh194/MLproject03`.
3. Configure:
   - **Language / Runtime:** `Docker`
   - **Dockerfile Path:** `Docker/Dockerfile`
   - **Docker Context:** `.`
4. Click **Deploy Web Service**. Render automatically injects `PORT`, and the container serves `app:app` via Gunicorn.

---

## Application Endpoints

| Route | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Landing page (`index.html`) with interactive sample preview |
| `/predictdata` | `GET` | Interactive prediction studio (`home.html`) with sliders, BMI calculator, presets, and live risk breakdown |
| `/predictdata` | `POST` | Accepts form fields (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) and renders predicted annual & monthly charges |

### Sample Prediction Test
Input: `age=29`, `sex="female"`, `bmi=27.9`, `children=0`, `smoker="yes"`, `region="southwest"`  
Output: **`$17,941.64`** / year

---

## Key Engineering Decisions & Interview Talking Points

1. **Why deduplicate before `train_test_split`?**  
   Over 51% of the raw CSV (`1,435 / 2,772`) consists of exact duplicate rows. Splitting first causes identical rows to appear in both train and test sets, artificially inflating R² through data leakage.
2. **Why embed `FeatureEngineer` inside `preprocessor.pkl`?**  
   Keeping binning logic inside the scikit-learn `Pipeline` eliminates duplicated code between training and `predict_pipeline.py`, guaranteeing identical feature transformations on live traffic.
3. **Why a separate `Docker/requirement_prod.txt` with pinned versions?**  
   Production serving only needs `Flask`, `gunicorn`, `numpy`, `pandas`, `scikit-learn`, `scipy`, and `joblib`—matching the exact versions that serialized `model.pkl` avoids pickle incompatibility and cuts image size/build time by dropping EDA and unused training libraries (`matplotlib`, `seaborn`, `catboost`, `xgboost`).
4. **Why Gunicorn instead of Flask's built-in server?**  
   Flask's dev server is single-process and not built for concurrent production traffic. Gunicorn manages worker processes and binds cleanly to Render's dynamic `$PORT`.

---

## Future Improvements

- **Target transformation:** Benchmark `np.log1p(charges)` / `TransformedTargetRegressor` to account for heavy right skew in medical charges and compare MAE/RMSE alongside R².
- **Feature comparison:** Run an ablation comparing continuous `age`/`bmi` (plus an explicit `smoker × bmi` interaction feature) against binned `age_range`/`bmi_range`.
- **Evaluation rigor:** Report full multi-metric results (MAE, RMSE, R², CV mean ± std) and keep the final test set strictly untouched during model selection.
- **Validation & API:** Add server-side input validation with user-friendly error messages and expose a JSON `/api/predict` endpoint.
- **Testing & CI/CD:** Add `pytest` unit/integration tests for `FeatureEngineer`, `PredictPipeline`, and Flask routes, automated with GitHub Actions.
- **Housekeeping:** Rename `templetes/` to standard `templates/`, flatten the nested folder path in `src/logger.py`, and consider migrating `pickle` artifacts to `joblib` or ONNX.

---

## Author

**Santhosh** — [GitHub](https://github.com/Santhosh194)
