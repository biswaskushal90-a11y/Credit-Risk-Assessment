# CreditLens — Credit Risk Prediction API

CreditLens predicts whether a loan applicant is likely to **default**. A tuned and calibrated **XGBoost** model is served through a **FastAPI** backend, with a small web UI (HTML/CSS/JS) on top.

You send applicant details (age, income, loan amount, grade, …) and get back a **default probability** and a **High Risk / Low Risk** decision.

---
## 🌐 Live Demo

Experience the **Credit Risk Assessment System** live:

🔗 **[Click Here to Access the Live Application](https://credit-risk-assessment-7t2z.onrender.com)**

The application is deployed on **Render**, making it accessible globally through a web browser. Users can interact with the system, submit applicant details, and receive credit risk predictions powered by the trained Machine Learning model.

> **Note:** If the application is inactive, the first request may take a few moments to load due to Render's free-tier hosting.
> ---
## Table of Contents

1. [What the project does](#1-what-the-project-does)
2. [Tech stack](#2-tech-stack)
3. [Project structure](#3-project-structure)
4. [End-to-end workflow (overview)](#4-end-to-end-workflow-overview)
5. [Part A — Model training workflow (notebook)](#5-part-a--model-training-workflow-notebook)
6. [Part B — Backend workflow (FastAPI)](#6-part-b--backend-workflow-fastapi)
7. [API reference](#7-api-reference)
8. [Input fields explained](#8-input-fields-explained)
9. [Running locally](#9-running-locally)
10. [Retraining the model](#10-retraining-the-model)
11. [Deployment notes](#11-deployment-notes)
12. [Limitations & future work](#12-limitations--future-work)

---

## 1. What the project does

- Takes **11 applicant/loan features** as JSON.
- Runs them through a saved scikit-learn pipeline (imputation → one-hot encoding → calibrated XGBoost).
- Returns the **probability of default** and compares it with a **tuned decision threshold** (`0.6349`) to label the applicant **High Risk** or **Low Risk**.

The threshold is not the default `0.5`. It was chosen to maximise the F1-score of the calibrated model, because the dataset is imbalanced (≈ 22% defaults).

---

## 2. Tech stack

| Layer | Tools |
|---|---|
| Data & modelling | pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn |
| Model persistence | joblib (`.pkl`) |
| Backend | FastAPI, Uvicorn, Pydantic v2 |
| Frontend | Static HTML / CSS / JS served by FastAPI |

---

## 3. Project structure

```
.
├── main.py                    # FastAPI app (backend)
├── requirements.txt           # Python dependencies
├── credit_risk_model.pkl      # Saved model (calibrated XGBoost pipeline)
├── best_threshold1.pkl        # Saved decision threshold (0.6349...)
├── codenew.ipynb              # Training notebook: EDA → model → save
├── credit_risk_dataset.csv    # Training dataset (32,581 rows)
├── static/                    # Frontend served by the backend
│   ├── index.html
│   ├── style.css
│   └── script.js
├── .gitignore
└── README.md
```

> `main.py` loads the two `.pkl` files from its own folder, and serves the `static/` folder, so keep this layout.

---

## 4. End-to-end workflow (overview)

```
 ┌───────────────────────── OFFLINE (notebook) ─────────────────────────┐
 │ CSV dataset → EDA → cleaning → split → preprocess → train & compare  │
 │ → tune XGBoost → calibrate probabilities → pick threshold → save     │
 └───────────────────────────────┬──────────────────────────────────────┘
                                 │  credit_risk_model.pkl + best_threshold1.pkl
                                 ▼
 ┌────────────────────────── ONLINE (backend) ──────────────────────────┐
 │ Server start → load model + threshold into memory                    │
 │ Browser/Client → POST /predict (JSON) → validate → DataFrame         │
 │ → predict_proba → compare with threshold → JSON response             │
 └──────────────────────────────────────────────────────────────────────┘
```

---

## 5. Part A — Model training workflow (notebook)

Everything below is done in `codenew.ipynb`.

### Step 1 — Load data
`credit_risk_dataset.csv` has **32,581 rows × 12 columns**. The target is `loan_status` (`1` = default, `0` = no default).

### Step 2 — Exploratory Data Analysis (EDA)
- **Missing values:** `person_emp_length` (895 missing) and `loan_int_rate` (3,116 missing).
- **Class imbalance:** 25,473 non-defaults vs 7,108 defaults.
- **Outliers:** a few ages above 100 and employment lengths above 60 years (e.g. 123 years).
- **Correlation with default:** strongest for `loan_percent_income` (0.38) and `loan_int_rate` (0.34).

### Step 3 — Data cleaning and validation
- Remove duplicate rows (32,581 → 32,416).
- Keep ages between 18 and 100.
- Remove rows where employment length is greater than age, or greater than 60 years.
- Remove rows where loan amount ≤ 0.

Final training set: about **31,522 rows**.

### Step 4 — Train / test split
80/20 split, `random_state=42`, **stratified** on the target so both sets keep the same default ratio.

### Step 5 — Handle class imbalance
- Logistic Regression: `class_weight="balanced"`.
- XGBoost: `scale_pos_weight = negatives / positives` (≈ 3.63).

### Step 6 — Preprocessing (inside the pipeline)
Preprocessing is wrapped in a `ColumnTransformer`, so the **exact same steps run at training and at prediction time**.

| Column type | Columns | Steps |
|---|---|---|
| Numeric (7) | `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length` | median imputation (+ standard scaling for Logistic Regression only) |
| Categorical (4) | `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file` | fill missing with `"Missing"` → one-hot encoding (`handle_unknown="ignore"`) |

### Step 7 — Compare models (5-fold stratified cross-validation)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.871 | 0.812 | 0.545 | 0.778 | 0.641 |
| **XGBoost** | **0.939** | **0.909** | **0.791** | **0.786** | **0.788** |

XGBoost clearly wins, so it becomes the final model.

### Step 8 — Hyperparameter tuning
The tuned parameters used in the notebook:

```
colsample_bytree = 0.842   gamma = 2.046      learning_rate = 0.0945
max_depth = 6              min_child_weight = 5
n_estimators = 313         subsample = 0.872
```

Test-set result (default 0.5 threshold): accuracy 0.92, precision 0.83, recall 0.80, F1 0.82.

### Step 9 — Probability calibration
Raw XGBoost scores are not always true probabilities. The tuned model is wrapped in
`CalibratedClassifierCV(method="sigmoid", cv=5)` (Platt scaling) so that e.g. "0.30" really means ≈ 30% default risk. A calibration curve compares before and after.

### Step 10 — Threshold optimisation
Using the precision-recall curve on the calibrated probabilities, the threshold with the **highest F1-score** is selected:

```
best_threshold1 = 0.6349249513442244
```

An applicant is flagged **High Risk** when `probability ≥ 0.6349`.

### Step 11 — Explainability (SHAP)
`shap.TreeExplainer` is used for:
- **Global explanation:** which features matter most overall (summary plot).
- **Local explanation:** why one applicant got their score (waterfall plot).

### Step 12 — Error analysis
False positives (safe applicants marked risky: 222) and false negatives (risky applicants marked safe: 268) were analysed on the test set at the default threshold.

### Step 13 — Save artifacts
```python
joblib.dump(calibrated_model, "credit_risk_model.pkl")
joblib.dump(best_threshold1,  "best_threshold1.pkl")
```
The saved model is the **full pipeline** (preprocessing + XGBoost + calibration), so the backend never has to re-implement any preprocessing.

---

## 6. Part B — Backend workflow (FastAPI)

All backend code is in `main.py`. Here is exactly what happens, in order.

### 6.1 Server startup (lifespan)
When Uvicorn starts the app, the `lifespan` function runs **once**:

1. `joblib.load("credit_risk_model.pkl")` → loads the calibrated pipeline.
2. `joblib.load("best_threshold1.pkl")` → loads the threshold and converts it to a Python `float`.
3. Both are stored in a module-level dictionary `ml_model`.

The model is loaded **once into memory**, not on every request, which keeps predictions fast. On shutdown, `ml_model.clear()` frees the memory.

### 6.2 Static frontend
`app.mount("/static", StaticFiles(...))` serves `style.css` and `script.js`. The route `GET /` returns `static/index.html`, which is the UI.

### 6.3 Request lifecycle for `POST /predict`

```
Client (browser / curl / Postman)
        │  JSON body
        ▼
1. FastAPI receives POST /predict
        ▼
2. Pydantic model `LoanApplication` validates the body
        │  wrong type / missing field → automatic 422 error
        ▼
3. data.model_dump() → Python dict
        ▼
4. pd.DataFrame([dict]) → 1-row DataFrame with the same column names used in training
        ▼
5. ml_model["model"].predict_proba(df)[:, 1][0]
        │  inside the pipeline: impute → one-hot encode → XGBoost → sigmoid calibration
        ▼
6. probability (float between 0 and 1)
        ▼
7. prediction = 1 if probability >= threshold else 0
        ▼
8. JSON response: probability, prediction, threshold, "High Risk" / "Low Risk"
```

### 6.4 Why this design works
- **No train/serve mismatch:** preprocessing lives inside the saved pipeline.
- **Input validation for free:** Pydantic rejects bad types before the model sees them.
- **Business-tuned decision:** the threshold is stored separately, so it can be changed without retraining.
- **Fast:** model is loaded once at startup.

---

## 7. API reference

Interactive docs are generated automatically at **`/docs`** (Swagger UI) and **`/redoc`**.

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the web UI (`static/index.html`) |
| `GET` | `/health` | Health check, returns `{"status": "ok"}` |
| `POST` | `/predict` | Returns default probability and risk label |

### `POST /predict`

**Example request**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 25,
    "person_income": 45000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3,
    "loan_intent": "PERSONAL",
    "loan_grade": "C",
    "loan_amnt": 10000,
    "loan_int_rate": 13.5,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4
  }'
```

**Response shape**

```json
{
  "default_probability": 0.0,
  "default_prediction": 0,
  "threshold": 0.6349249513442244,
  "Result": "Low Risk"
}
```

| Field | Meaning |
|---|---|
| `default_probability` | Calibrated probability (0–1) that the applicant defaults |
| `default_prediction` | `1` if probability ≥ threshold, otherwise `0` |
| `threshold` | The decision cut-off used (≈ 0.6349) |
| `Result` | `"High Risk"` or `"Low Risk"` |

> The `default_probability` value above is a placeholder; the real value depends on the input.

---

## 8. Input fields explained

| Field | Type | Description | Allowed values seen in training data |
|---|---|---|---|
| `person_age` | int | Applicant age in years | 20–94 |
| `person_income` | float | Annual income | — |
| `person_home_ownership` | str | Housing situation | `RENT`, `OWN`, `MORTGAGE`, `OTHER` |
| `person_emp_length` | float | Employment length in years | 0–41 (rows above 60 were removed) |
| `loan_intent` | str | Purpose of loan | `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | str | Lender's risk grade | `A`, `B`, `C`, `D`, `E`, `F`, `G` |
| `loan_amnt` | int | Loan amount requested | — |
| `loan_int_rate` | float | Interest rate (%) | roughly 5.4–23.2 |
| `loan_percent_income` | float | Loan amount ÷ income | 0–0.83 |
| `cb_person_default_on_file` | str | Previous default on credit file | `Y`, `N` |
| `cb_person_cred_hist_length` | int | Credit history length in years | — |

Use upper-case values for the categorical fields exactly as listed. An unseen category will not crash the model (`handle_unknown="ignore"`), but it will be treated as "none of the known categories", which gives unreliable results.

---

## 9. Running locally

**Prerequisites:** Python 3.10+

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the server
uvicorn main:app --reload
```

Open:
- App UI: http://127.0.0.1:8000/
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

### Important: pin your scikit-learn / XGBoost versions
The `.pkl` files only load reliably with the **same scikit-learn and XGBoost versions used for training**. Find them on the training machine:

```bash
pip show scikit-learn xgboost
```

then pin them in `requirements.txt`, for example `scikit-learn==1.x.x` and `xgboost==x.x.x`. A version mismatch can cause load errors or silently different predictions.

---

## 10. Retraining the model

1. Open `codenew.ipynb` and run all cells top to bottom (the CSV must be in the same folder).
2. The last cells write `credit_risk_model.pkl` and `best_threshold1.pkl`.
3. Replace the old `.pkl` files next to `main.py` and restart the server.
4. Update the pinned library versions in `requirements.txt` to match the environment you trained in.

---

## 11. Deployment notes

- Start command for most hosts: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- The `.pkl` files and the `static/` folder must be deployed together with `main.py`.
- Only `pip install -r requirements.txt` is needed at build time.

---

## 12. Limitations & future work

- **Threshold chosen on the test set.** The 0.6349 cut-off was picked using the same held-out test data used for evaluation, so reported metrics are slightly optimistic. A separate validation split would be cleaner.
- **No data-cleaning rules in the API.** The cleaning from training (age 18–100, employment length ≤ age and ≤ 60, loan amount > 0) is not enforced at prediction time. Adding Pydantic constraints (e.g. `Field(ge=18, le=100)`) would block unrealistic inputs.
- **`loan_percent_income` is user-supplied.** It could be computed as `loan_amnt / person_income` on the server to avoid inconsistent inputs.
- **Dataset scope.** The data is a public credit-risk dataset with mostly young applicants (median age 26); the model should not be treated as production-ready for real lending decisions without further validation, fairness checks and monitoring.
- **Ideas:** return SHAP-based reasons with each prediction, add automated tests, add a Dockerfile, add request logging.
