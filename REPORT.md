# Short Report: Employee Attrition Prediction System (Case Study No. 190)

**Module:** Supervised Learning – Classification (CO5) | **Program:** B.Tech CSE 2025–29 (Semester III)

---

## 1. Problem & Dataset
Employee turnover increases recruitment costs and disrupts team productivity. To help HR proactively identify retention risks, we built a supervised classification system using a **1,000-record synthetic HR dataset** (`data/employee_attrition.csv`, 21.5% attrition rate) containing `age`, `job_role`, `salary`, `experience`, `overtime`, `satisfaction` (1–5), `work_life_balance` (1–4), and `attrition` (`Yes`/`No`).

## 2. Methodology & Preprocessing
All modeling was implemented in `Employee_Attrition_Prediction.ipynb` using an 80/20 stratified train-test split (`800` train / `200` test). A Scikit-Learn `ColumnTransformer` applies `StandardScaler` to numerical features and `OneHotEncoder(handle_unknown="ignore")` to categorical features (`job_role`, `overtime`). Because attrition is an imbalanced class (21.5%), all models were trained with `class_weight="balanced"`.

## 3. Model Comparison & Selection
| Classifier | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **80.00%** | **53.06%** | 60.47% | **0.5652** | 0.8178 | 0.5806 |
| Logistic Regression | 73.50% | 43.06% | **72.09%** | 0.5391 | **0.8267** | **0.5809** |
| Decision Tree | 72.00% | 40.85% | 67.44% | 0.5088 | 0.7523 | 0.5244 |

**Selection Justification:** **Random Forest** (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=4`) was selected as the final model because it achieved the highest holdout **F1-Score (0.5652)** and **Accuracy (80.00%)**, balancing false positives and missed attrition risks better than Decision Tree and Logistic Regression while modeling non-linear interactions (e.g., overtime combined with low satisfaction and lower salary). Feature analysis identified `experience`, `salary`, `age`, `satisfaction`, and `overtime` as the strongest attrition indicators.

## 4. Deployment Architecture
The complete preprocessing + Random Forest `Pipeline` was serialized to `attrition_model.joblib` using `joblib` and integrated into `app.py` (Streamlit). The web app provides real-time attrition probability scoring, risk tiering (`Low`, `Moderate`, `High`), observed risk signals, model comparison charts, and one-click sample presets (e.g., Low-Risk profile: `14.8%` vs. High-Risk profile: `96.0%`), ready for **Streamlit Community Cloud** deployment via GitHub.

## 5. Privacy, Bias & Responsible Use
- **Privacy & Synthetic Data:** This capstone uses synthetic data with no real employee PII; any production deployment must enforce encryption and role-based access control.
- **Algorithmic Bias:** Compensation, role, and age features can reflect historical bias; HR teams should audit predictions regularly across groups.
- **Human-in-the-Loop:** Predictions are strictly intended to **support employee engagement initiatives** (workload reviews, coaching, retention check-ins) and **must never be used as the sole basis for employment decisions**.
