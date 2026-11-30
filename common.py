"""Shared code for the churn-risk pilot (Stage 1 prototype).

Data: Bank Customer Churn dataset (Kaggle, gauravtopre). Educational proxy only.
It covers France, Germany and Spain, not Nigeria. Retrain on the bank's own data
before any live use.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Bank_Customer_Churn_Prediction.csv"
OUT = ROOT / "outputs"
SEED = 42
TEST_SIZE = 0.20
CAPACITY_FRACTION = 0.10      # share of customers retention staff can contact per run
CONTROL_SHARE = 0.20          # share of flagged customers held back as a control group
TIER_WEIGHT = {"High": 1.0, "Medium": 0.7, "Low": 0.4}   # ASSUMPTION: tune with the bank's finance team
TARGET = "churn"
ID_COL = "customer_id"

AGE_BINS = [0, 29, 39, 44, 54, 64, 120]
AGE_LABELS = ["<30", "30-39", "40-44", "45-54", "55-64", "65+"]


def load(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = {ID_COL, "credit_score", "country", "gender", "age", "tenure", "balance",
              "products_number", "credit_card", "active_member", "estimated_salary", TARGET}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["age_band"] = pd.cut(x["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    x["products_group"] = x["products_number"].clip(upper=3).map({1: "1", 2: "2", 3: "3+"})
    x["zero_balance"] = (x["balance"] == 0).astype(int)
    return x


NUMERIC = ["credit_score", "tenure", "balance", "estimated_salary"]
BINARY = ["credit_card", "active_member", "zero_balance"]
CATEGORICAL = ["country", "age_band", "products_group"]  # gender is excluded from the model and used only in the fairness audit
FEATURES = NUMERIC + BINARY + CATEGORICAL


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def value_cutoffs(train: pd.DataFrame) -> tuple[float, float]:
    """Terciles of positive balances, computed on training data only."""
    pos = train.loc[train["balance"] > 0, "balance"]
    return float(pos.quantile(1 / 3)), float(pos.quantile(2 / 3))


def value_tier(balance: pd.Series, cuts: tuple[float, float]) -> pd.Series:
    """Simple customer-value proxy from balance. Zero balance counts as Low."""
    lo, hi = cuts
    return pd.Series(np.select([balance >= hi, balance >= lo], ["High", "Medium"], "Low"), index=balance.index)


PRETTY = {
    "active_member": "Inactive member",
    "zero_balance": "Zero balance",
    "credit_card": "Holds a credit card",
    "credit_score": "Credit score",
    "tenure": "Tenure",
    "balance": "Account balance",
    "estimated_salary": "Estimated salary",
}


def pretty(feature_name: str) -> str:
    kind, _, rest = feature_name.partition("__")
    if kind == "cat":
        col, _, val = rest.partition("_")
        for c in CATEGORICAL:
            if rest.startswith(c + "_"):
                col, val = c, rest[len(c) + 1:]
        label = {"country": "Country", "age_band": "Age band", "products_group": "Products held"}[col]
        return f"{label}: {val}"
    return PRETTY.get(rest, rest)
