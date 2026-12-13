# Employee Attrition Prediction System (Case Study No. 190)

**Module:** Supervised Learning – Classification (CO5) | B.Tech CSE 2025–29 (Machine Learning Fundamentals, Semester III)

An end-to-end Machine Learning and HR Analytics application that predicts employee attrition risk using a Scikit-Learn classification pipeline, serialized with `joblib`, and deployed with an interactive **Streamlit** web interface.

**Live Deployed App:** https://employee-attrition-prediction-kldtvjk7t3f7gmwqndkjcz.streamlit.app/

---

## Project Structure

```text
├── app.py                              # Streamlit HR Analytics & Prediction App
├── attrition_model.joblib              # Serialized Scikit-Learn Pipeline (Random Forest)
├── model_metrics.json                  # Saved evaluation metrics & feature importances
├── Employee_Attrition_Prediction.ipynb # Full EDA, training, comparison & evaluation notebook
├── generate_data.py                    # Reproducible synthetic dataset generator (1,000 records)
├── data/
│   └── employee_attrition.csv          # Synthetic employee dataset (1,000 rows, 21.5% attrition)
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud deployment
├── REPORT.md                           # One-page summary report of model & deployment
└── README.md                           # Project documentation
```

---

## Dataset Summary

- **Source:** Synthetic HR dataset (`data/employee_attrition.csv`, 1,000 employee records, 21.5% attrition rate) generated via `generate_data.py`.
- **Features:**
  - `age` (22–60)
  - `job_role` (`Software Engineer`, `Sales Executive`, `Data Analyst`, `Customer Support`, `HR Specialist`, `Product Manager`, `Operations Manager`)
  - `salary` (Annual salary in USD)
  - `experience` (Years of experience)
  - `overtime` (`Yes` / `No`)
  - `satisfaction` (1 = Very Low to 5 = Very High)
  - `work_life_balance` (1 = Poor to 4 = Excellent)
- **Target:** `attrition` (`Yes` / `No`)

---

## Model Comparison & Selection

All three classifiers were trained inside a `ColumnTransformer` + `Pipeline` (`StandardScaler` for numeric features, `OneHotEncoder(handle_unknown="ignore")` for categorical features) using an 80/20 stratified train-test split (`random_state=42`) and `class_weight="balanced"` to address class imbalance:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.8000** | **0.5306** | 0.6047 | **0.5652** | 0.8178 | 0.5806 |
| Logistic Regression | 0.7350 | 0.4306 | **0.7209** | 0.5391 | **0.8267** | **0.5809** |
| Decision Tree | 0.7200 | 0.4085 | 0.6744 | 0.5088 | 0.7523 | 0.5244 |

**Why Random Forest was selected:**
Random Forest achieved the highest holdout **F1-Score (0.5652)**, highest **Accuracy (80.0%)**, and highest **Precision (53.1%)** while maintaining strong Recall (60.5%) and ROC-AUC (0.8178). Unlike a single Decision Tree, the ensemble reduces variance and captures non-linear interactions between overtime, job satisfaction, compensation, and experience.

### Top Attrition Drivers (Random Forest Feature Importance)
1. `experience` (0.171)
2. `salary` (0.157)
3. `age` (0.153)
4. `satisfaction` (0.146)
5. `overtime_Yes` / `overtime_No` (0.135 / 0.101)
6. `work_life_balance` (0.069)

---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Sample Demo Predictions
- **Low-Risk Profile** (`Age 38, Product Manager, $115,000, 10 yrs, Overtime=No, Satisfaction=5, WLB=4`): **14.8%** Attrition Probability (**Low Risk / Stay**)
- **High-Risk Profile** (`Age 26, Sales Executive, $44,000, 2 yrs, Overtime=Yes, Satisfaction=1, WLB=1`): **96.0%** Attrition Probability (**High Risk / Leave**)

![Low-Risk Prediction Demo](screenshots/low_risk_demo.png)
![High-Risk Prediction Demo](screenshots/high_risk_demo.png)

---

## Ethical Considerations & Deployment Guidelines

- **Synthetic Data:** No real employee personally identifiable information (PII) is used.
- **Privacy & Bias:** Historical HR attributes (salary, age, job role) can encode organizational disparities. Production systems require strict access controls and periodic fairness audits across demographic and role groups.
- **Decision-Support Only:** Predictions **must only support proactive employee engagement initiatives** (e.g., workload balancing, mentorship, compensation benchmarking) and **must never be used as the sole basis for employment decisions** (such as termination, demotion, or hiring).
