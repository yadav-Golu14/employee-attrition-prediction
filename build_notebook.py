"""Build Employee_Attrition_Prediction.ipynb programmatically."""

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


cells = [
    md_cell(
        """# Case Study No. 190: Employee Attrition Prediction System Using Machine Learning
**Module:** Supervised Learning – Classification | CO5

## 1. Problem Statement & Objectives
An organisation is experiencing employee turnover and wants to understand which employees may be at risk of leaving the company. Employee attrition affects recruitment expenses, productivity, and organisational performance.

**Objectives:**
- **Dataset Preparation:** Use ~1,000 synthetic employee records containing age, job role, salary, experience, overtime, satisfaction, work-life balance, and attrition status.
- **Scikit-Learn Classification:** Train at least three classifiers: Logistic Regression, Decision Tree, and Random Forest.
- **Model Evaluation:** Compare Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- **Feature Analysis:** Identify key factors associated with employee attrition.
- **Joblib Serialization:** Save the final selected model pipeline for deployment in a Streamlit web application."""
    ),
    code_cell(
        """import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 110"""
    ),
    md_cell("## 2. Dataset Loading & Inspection"),
    code_cell(
        """df = pd.read_csv("data/employee_attrition.csv")
print(f"Dataset shape: {df.shape}")
print("\\nMissing values per column:")
print(df.isnull().sum())
print("\\nTarget distribution:")
print(df["attrition"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")
df.head()"""
    ),
    code_cell(
        """df.describe(include="all").T"""
    ),
    md_cell("## 3. Exploratory Data Analysis (EDA)"),
    code_cell(
        """fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1. Attrition by Overtime
overtime_rate = df.groupby("overtime")["attrition"].apply(lambda s: (s == "Yes").mean() * 100)
sns.barplot(x=overtime_rate.index, y=overtime_rate.values, ax=axes[0, 0], palette=["#4CAF50", "#E53935"])
axes[0, 0].set_title("Attrition Rate by Overtime (%)")
axes[0, 0].set_ylabel("Attrition Rate (%)")
axes[0, 0].set_xlabel("Overtime")

# 2. Attrition by Satisfaction
sat_rate = df.groupby("satisfaction")["attrition"].apply(lambda s: (s == "Yes").mean() * 100)
sns.barplot(x=sat_rate.index, y=sat_rate.values, ax=axes[0, 1], color="#3F51B5")
axes[0, 1].set_title("Attrition Rate by Satisfaction Level (1-5)")
axes[0, 1].set_ylabel("Attrition Rate (%)")
axes[0, 1].set_xlabel("Satisfaction (1=Very Low, 5=Very High)")

# 3. Attrition by Work-Life Balance
wlb_rate = df.groupby("work_life_balance")["attrition"].apply(lambda s: (s == "Yes").mean() * 100)
sns.barplot(x=wlb_rate.index, y=wlb_rate.values, ax=axes[1, 0], color="#009688")
axes[1, 0].set_title("Attrition Rate by Work-Life Balance (1-4)")
axes[1, 0].set_ylabel("Attrition Rate (%)")
axes[1, 0].set_xlabel("Work-Life Balance (1=Poor, 4=Excellent)")

# 4. Attrition by Job Role
role_rate = (
    df.groupby("job_role")["attrition"]
    .apply(lambda s: (s == "Yes").mean() * 100)
    .sort_values(ascending=False)
)
sns.barplot(y=role_rate.index, x=role_rate.values, ax=axes[1, 1], color="#FF7043")
axes[1, 1].set_title("Attrition Rate by Job Role (%)")
axes[1, 1].set_xlabel("Attrition Rate (%)")
axes[1, 1].set_ylabel("Job Role")

plt.tight_layout()
plt.show()"""
    ),
    code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df, x="attrition", y="salary", ax=axes[0], palette=["#4CAF50", "#E53935"])
axes[0].set_title("Salary Distribution by Attrition Status")
axes[0].set_ylabel("Annual Salary (USD)")

sns.boxplot(data=df, x="attrition", y="experience", ax=axes[1], palette=["#4CAF50", "#E53935"])
axes[1].set_title("Experience Distribution by Attrition Status")
axes[1].set_ylabel("Years of Experience")

plt.tight_layout()
plt.show()"""
    ),
    md_cell(
        """## 4. Data Preprocessing & Stratified Train-Test Split
We separate features (`X`) and binary target (`y`: `Yes` -> 1, `No` -> 0), then build a `ColumnTransformer` that applies:
- `StandardScaler` to numerical features (`age`, `salary`, `experience`, `satisfaction`, `work_life_balance`)
- `OneHotEncoder(handle_unknown="ignore")` to categorical features (`job_role`, `overtime`)"""
    ),
    code_cell(
        """feature_cols = [
    "age",
    "job_role",
    "salary",
    "experience",
    "overtime",
    "satisfaction",
    "work_life_balance",
]
numeric_features = ["age", "salary", "experience", "satisfaction", "work_life_balance"]
categorical_features = ["job_role", "overtime"]

X = df[feature_cols].copy()
y = (df["attrition"] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
print(f"Train attrition rate: {y_train.mean():.3f} | Test attrition rate: {y_test.mean():.3f}")"""
    ),
    md_cell(
        """## 5. Model Training & Performance Comparison
We train three Scikit-Learn classifiers inside full preprocessing pipelines:
1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Random Forest Classifier**"""
    ),
    code_cell(
        """models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()

    results.append(
        {
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1-Score": round(f1_score(y_test, y_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "CV F1 (5-fold)": round(cv_f1, 4),
        }
    )

results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
results_df"""
    ),
    code_cell(
        """# Visual comparison of evaluation metrics
metrics_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)

plt.figure(figsize=(10, 5))
sns.barplot(data=metrics_melted, x="Metric", y="Score", hue="Model")
plt.ylim(0, 1.05)
plt.title("Model Performance Comparison on Holdout Test Set")
plt.legend(title="Classifier", loc="lower right")
plt.tight_layout()
plt.show()"""
    ),
    code_cell(
        """# Confusion matrices for all three classifiers
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, pipe) in zip(axes, trained_pipelines.items()):
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["Stay (No)", "Leave (Yes)"],
        yticklabels=["Stay (No)", "Leave (Yes)"],
    )
    ax.set_title(f"{name}\\nConfusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.show()"""
    ),
    md_cell("## 6. Feature Analysis (Attrition Drivers)"),
    code_cell(
        """# Extract feature names and Random Forest importances
rf_pipe = trained_pipelines["Random Forest"]
ohe_features = (
    rf_pipe.named_steps["preprocessor"]
    .named_transformers_["cat"]
    .get_feature_names_out(categorical_features)
)
all_feature_names = np.concatenate([numeric_features, ohe_features])
rf_importances = rf_pipe.named_steps["classifier"].feature_importances_

feat_imp_df = (
    pd.DataFrame({"Feature": all_feature_names, "Importance": rf_importances})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)

plt.figure(figsize=(9, 5))
sns.barplot(data=feat_imp_df.head(10), x="Importance", y="Feature", color="#3949AB")
plt.title("Top 10 Features Associated with Employee Attrition (Random Forest)")
plt.tight_layout()
plt.show()

feat_imp_df.head(10)"""
    ),
    md_cell(
        """## 7. Final Model Selection & Joblib Serialization
We select the top-performing model by F1-Score (balancing Precision and Recall on the minority attrition class) and save the complete Scikit-Learn `Pipeline` using `joblib`."""
    ),
    code_cell(
        """best_model_name = results_df.iloc[0]["Model"]
best_pipeline = trained_pipelines[best_model_name]

print(f"Selected Final Model: {best_model_name}")
print("\\nDetailed Classification Report:")
print(classification_report(y_test, best_pipeline.predict(X_test), target_names=["No Attrition", "Attrition"]))

# Save pipeline and metrics metadata
joblib.dump(best_pipeline, "attrition_model.joblib")
metadata = {
    "selected_model": best_model_name,
    "dataset_rows": int(len(df)),
    "attrition_rate": round(float(y.mean()), 4),
    "metrics": results_df.to_dict(orient="records"),
    "top_features": feat_imp_df.head(8).to_dict(orient="records"),
}
Path("model_metrics.json").write_text(json.dumps(metadata, indent=2))
print("Saved attrition_model.joblib and model_metrics.json successfully.")

# Verify reload and sample inference
reloaded_model = joblib.load("attrition_model.joblib")
sample_employee = pd.DataFrame(
    [
        {
            "age": 28,
            "job_role": "Sales Executive",
            "salary": 45000,
            "experience": 2,
            "overtime": "Yes",
            "satisfaction": 2,
            "work_life_balance": 1,
        }
    ]
)
prob = reloaded_model.predict_proba(sample_employee)[0, 1]
print(f"Sample High-Risk Employee Attrition Probability: {prob:.2%}")"""
    ),
    md_cell(
        """## 8. Ethical Considerations & Deployment Guidelines
1. **Synthetic Dataset:** This project uses a synthetic 1,000-record dataset designed to reflect realistic HR relationships without exposing real employee PII.
2. **Privacy & Fairness:** Employee data (salary, satisfaction, work-life balance, age) is sensitive. Models trained on historical HR data can inherit demographic or role-based biases (for example, penalizing age or specific job families). Regular fairness audits and strict access controls are required in production.
3. **Human-in-the-Loop Policy:** Attrition risk predictions **must only be used to support proactive employee engagement initiatives** (such as workload balancing, career coaching, or compensation reviews) and **must never be used as the sole basis for employment decisions** such as termination, demotion, or hiring."""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

Path("Employee_Attrition_Prediction.ipynb").write_text(json.dumps(notebook, indent=2))
print("Created Employee_Attrition_Prediction.ipynb")
