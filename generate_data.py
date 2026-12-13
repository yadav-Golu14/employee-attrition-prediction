"""Generate a synthetic employee attrition dataset (1,000 records) for Case Study 190."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_employee_attrition_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic HR dataset with 1,000 employee records."""
    rng = np.random.default_rng(seed)

    job_roles = [
        "Software Engineer",
        "Sales Executive",
        "Data Analyst",
        "Customer Support",
        "HR Specialist",
        "Product Manager",
        "Operations Manager",
    ]
    role_probs = [0.24, 0.18, 0.14, 0.15, 0.10, 0.10, 0.09]
    role_base_salary = {
        "Software Engineer": 78000,
        "Sales Executive": 56000,
        "Data Analyst": 68000,
        "Customer Support": 42000,
        "HR Specialist": 54000,
        "Product Manager": 92000,
        "Operations Manager": 74000,
    }
    role_stress = {
        "Software Engineer": 0.15,
        "Sales Executive": 0.55,
        "Data Analyst": 0.10,
        "Customer Support": 0.60,
        "HR Specialist": 0.05,
        "Product Manager": 0.25,
        "Operations Manager": 0.20,
    }

    ages = rng.integers(22, 61, size=n_samples)
    roles = rng.choice(job_roles, size=n_samples, p=role_probs)

    # Experience bounded by age - 21, skewed slightly toward 1-15 years
    max_exp = np.maximum(1, ages - 21)
    raw_exp = np.round(rng.beta(2.0, 3.2, size=n_samples) * max_exp).astype(int)
    experience = np.clip(raw_exp, 0, max_exp)

    # Salary depends on role base + experience + noise
    base_salaries = np.array([role_base_salary[r] for r in roles], dtype=float)
    salary = (
        base_salaries
        + experience * rng.normal(2600, 450, size=n_samples)
        + rng.normal(0, 6500, size=n_samples)
    )
    salary = np.round(np.clip(salary, 28000, 185000), -2).astype(int)

    # Overtime: ~32% overall, slightly higher in Sales/Support/PM
    overtime_prob = np.array(
        [0.25 + 0.20 * role_stress[r] for r in roles]
    )
    overtime = np.where(rng.random(n_samples) < overtime_prob, "Yes", "No")

    # Satisfaction (1 to 5): negatively affected by overtime
    sat_latent = (
        3.45
        - 0.65 * (overtime == "Yes").astype(float)
        + rng.normal(0, 1.05, size=n_samples)
    )
    satisfaction = np.clip(np.round(sat_latent), 1, 5).astype(int)

    # Work-life balance (1 to 4): negatively affected by overtime
    wlb_latent = (
        2.85
        - 0.70 * (overtime == "Yes").astype(float)
        + rng.normal(0, 0.80, size=n_samples)
    )
    work_life_balance = np.clip(np.round(wlb_latent), 1, 4).astype(int)

    # Attrition log-odds driven by realistic HR factors
    role_risk = np.array([role_stress[r] for r in roles])
    salary_ratio = salary / base_salaries  # <1 means underpaid relative to role

    logit = (
        -1.35
        - 0.78 * (satisfaction - 3.0)
        - 0.68 * (work_life_balance - 2.5)
        + 1.35 * (overtime == "Yes").astype(float)
        - 0.08 * np.minimum(experience, 15)
        - 1.45 * (salary_ratio - 1.15)
        + 0.75 * role_risk
        - 0.025 * (ages - 35)
        + rng.normal(0, 0.45, size=n_samples)
    )
    prob_attrition = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.random(n_samples) < prob_attrition, "Yes", "No")

    df = pd.DataFrame(
        {
            "age": ages,
            "job_role": roles,
            "salary": salary,
            "experience": experience,
            "overtime": overtime,
            "satisfaction": satisfaction,
            "work_life_balance": work_life_balance,
            "attrition": attrition,
        }
    )
    return df


if __name__ == "__main__":
    output_path = Path("data/employee_attrition.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_employee_attrition_data(n_samples=1000, seed=42)
    df.to_csv(output_path, index=False)
    attrition_rate = (df["attrition"] == "Yes").mean() * 100
    print(f"Saved {len(df)} records to {output_path} (Attrition rate: {attrition_rate:.1f}%)")
