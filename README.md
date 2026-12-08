# Incremental
### Causal Uplift ML & Email Targeting API

An end-to-end causal uplift modeling and prediction service built on the Kevin Hillstrom MineThatData email marketing dataset (64,000 customer records). The project compares XGBoost S-Learner and T-Learner meta-learners to estimate individual treatment effects (uplift) and serves real-time targeting recommendations via FastAPI.

## Methodology

1. **Leak-Free Data Splitting:** Stratified 60% Train (38,400) / 20% Validation (12,800) / 20% Test (12,800) split, with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) fit strictly on `X_train`.
2. **Feature Engineering:** Added `log_history` ($\log(1 + \text{history})$), `spend_velocity` ($\frac{\text{history}}{\text{recency} + 1}$), and `both_mens_womens` ($\text{mens} \times \text{womens}$).
3. **Fair Hyperparameter Tuning:** Both S-Learner and T-Learner were tuned across the same validation grid (`max_depth`, `learning_rate`, `min_child_weight`) using Validation AUUC.
4. **Statistical Verification:** Evaluated on the held-out test set with 1,000 non-parametric bootstrap resamples to compute 95% confidence intervals and head-to-head significance.
5. **Model Serving & Guardrails:** Packaged the winning S-Learner pipeline into `src/train.py` (with an automated `Test AUUC > 40.0` quality gate), `app/main.py` (FastAPI), and a 12-test `pytest` suite.

## Key Results (Held-Out Test Set)

| Model | Test AUUC | AUUC 95% CI | Test Uplift@10% | Uplift@10% 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| S-Learner (Production) | 46.74 | [16.29, 76.26] | 12.49% | [8.08%, 16.90%] |
| T-Learner (Comparison) | 29.20 | [-0.19, 60.37] | 10.09% | [5.76%, 14.13%] |
| Random Baseline | 9.11 | — | 8.40% | — |

* **Statistical Significance:** Across 1,000 bootstrap samples, the S-Learner outperformed the T-Learner in **95.3%** of resamples ($p < 0.05$).
* **Direct 2-Week Spend ROI:** Assuming a $0.50 email delivery cost and measuring actual 2-week customer `spend` on the held-out test set:
  * **Blanket Campaign (100%):** $6,400 cost, $2,839 net profit, **44.4% ROI**
  * **Top 10% Targeting:** $640 cost (90% saved), $1,860 net profit, **290.6% ROI**
  * **Top 40% Targeting:** $2,560 cost (60% saved), **$3,378 net profit** (+19% more profit than emailing everyone), **131.9% ROI**

## Visualizations

### Qini Curves (Validation & Test)
![Qini Curves](notebooks/figures/07_qini_curves.png)

### Behavioral Quadrant Segmentation
![Behavioral Quadrants](notebooks/figures/08_uplift_distribution_quadrants.png)

### Feature Drivers (TreeSHAP)
![SHAP Beeswarm](notebooks/figures/10_shap_beeswarm.png)

### Business Impact (Direct 2-Week Spend)
![Business Impact](notebooks/figures/11_business_impact.png)

## Project Structure

```text
causal-uplift-service/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI service (/health, /predict)
├── data/
│   └── minethatdata.csv     # Hillstrom MineThatData dataset
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Modeling_and_Evaluation.ipynb
│   └── figures/             # Generated evaluation plots
├── src/
│   └── train.py             # Standalone training & .joblib export script
├── tests/
│   ├── test_api.py          # FastAPI, feature engineering, and quadrant tests
│   └── test_pipeline.py     # Raw data contract and schema validation tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train and Export the Model
```bash
python src/train.py
```
This trains the S-Learner, verifies the `Test AUUC > 40.0` quality gate, and saves `models/uplift_pipeline.joblib`.

### 3. Run the FastAPI Service
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation, or send a `POST /predict` request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "recency": 2,
    "history": 250.0,
    "mens": 1,
    "womens": 1,
    "zip_code": "Urban",
    "newbie": 0,
    "channel": "Web"
  }'
```

### 4. Run Tests
```bash
pytest -v
```
