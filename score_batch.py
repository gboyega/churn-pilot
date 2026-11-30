"""Daily-batch scoring: ranked review list with reason codes, value tier and pilot arm.

Usage:
  python score_batch.py                      # scores the held-out test customers
  python score_batch.py --input new.csv      # scores a new file with the same columns
  python score_batch.py --capacity 0.05      # flag the top 5%
Nothing here contacts a customer. A person approves every customer-facing action.
"""
import argparse
import joblib
import numpy as np
import pandas as pd

import common as c


BINARY_LABELS = {
    "active_member": {0: "Inactive member", 1: "Active member"},
    "credit_card": {0: "No credit card", 1: "Holds a credit card"},
    "zero_balance": {0: "Non-zero balance", 1: "Zero balance"},
}
NUMERIC_LABELS = {"credit_score": "credit score", "tenure": "tenure", "balance": "account balance",
                  "estimated_salary": "estimated salary"}


def reason_codes(pipe, X: pd.DataFrame, top_n=3) -> list[str]:
    """Top risk-increasing factors per customer, relative to the average customer in the batch.

    Logistic regression only. Each factor is labelled with the customer's actual state
    (for example 'Inactive member' or 'Products held: 1'), never with a protective state.
    """
    pre, lr = pipe.steps[0][1], pipe.steps[-1][1]
    Z = pre.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    names = list(pre.get_feature_names_out())
    coef, mean = lr.coef_[0], Z.mean(axis=0)
    labels, contribs = [], []
    for col in c.NUMERIC:
        j = names.index(f"num__{col}")
        contribs.append((Z[:, j] - mean[j]) * coef[j])
        labels.append(np.where(Z[:, j] > mean[j], "Higher ", "Lower ") + NUMERIC_LABELS[col])
    for col in c.BINARY:
        j = names.index(f"bin__{col}")
        contribs.append((Z[:, j] - mean[j]) * coef[j])
        labels.append(np.where(Z[:, j] > 0.5, BINARY_LABELS[col][1], BINARY_LABELS[col][0]))
    for col in c.CATEGORICAL:
        idx = [j for j, n in enumerate(names) if n.startswith(f"cat__{col}_")]
        contribs.append((Z[:, idx] * coef[idx]).sum(axis=1) - (mean[idx] * coef[idx]).sum())
        active = Z[:, idx].argmax(axis=1)
        labels.append(np.array([c.pretty(names[idx[a]]) for a in active]))
    C, L = np.column_stack(contribs), np.column_stack(labels)
    out = []
    for r in range(len(X)):
        order = [k for k in np.argsort(-C[r])[:top_n] if C[r, k] > 0.05]
        out.append("; ".join(L[r, k] for k in order) or "No strong single driver")
    return out


def score(raw: pd.DataFrame, bundle: dict, capacity: float = c.CAPACITY_FRACTION,
          control_share: float = c.CONTROL_SHARE) -> pd.DataFrame:
    """Score customers and return the ranked review list (used by the CLI and the web app)."""
    pipe = bundle["model"]
    df = c.engineer(raw)
    df["churn_probability"] = pipe.predict_proba(df[c.FEATURES])[:, 1]
    df["value_tier"] = c.value_tier(df["balance"], bundle["value_cuts"])
    df["priority_score"] = df["churn_probability"] * df["value_tier"].map(c.TIER_WEIGHT)
    df["reasons"] = reason_codes(pipe, df[c.FEATURES]) if bundle["explainable"] else "n/a (model not explainable by coefficients)"

    k = max(1, int(round(len(df) * capacity)))
    ranked = df.sort_values(["priority_score", "churn_probability"], ascending=False, kind="stable").reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    ranked["flagged_for_review"] = ranked["rank"] <= k

    # Randomised pilot arm among flagged customers: treatment vs untreated control.
    rng = np.random.default_rng(c.SEED)
    arm = pd.Series("not flagged", index=ranked.index)
    flagged = ranked.index[ranked["flagged_for_review"]]
    n_ctrl = int(round(len(flagged) * control_share))
    ctrl = set(rng.choice(flagged, size=n_ctrl, replace=False)) if n_ctrl else set()
    arm.loc[flagged] = ["control (no outreach)" if i in ctrl else "treatment (staff review and outreach)" for i in flagged]
    ranked["pilot_arm"] = arm
    ranked["required_human_step"] = np.where(ranked["flagged_for_review"], "Approve customer-facing message before sending", "")
    return ranked


OUTPUT_COLS = ["rank", c.ID_COL, "churn_probability", "value_tier", "priority_score", "reasons", "flagged_for_review",
               "pilot_arm", "required_human_step", "age", "country", "products_number", "active_member", "balance"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--capacity", type=float, default=c.CAPACITY_FRACTION)
    ap.add_argument("--control-share", type=float, default=c.CONTROL_SHARE)
    ap.add_argument("--out", default=str(c.OUT / "ranked_review_list.csv"))
    a = ap.parse_args()

    bundle = joblib.load(c.OUT / "pilot_model.joblib")
    raw = c.load(a.input) if a.input else c.load()
    if not a.input:
        raw = raw.loc[bundle["test_index"]]
    ranked = score(raw, bundle, a.capacity, a.control_share)

    cols = OUTPUT_COLS + ([c.TARGET] if c.TARGET in ranked.columns else [])   # churn kept only for back-testing
    ranked[cols].round({"churn_probability": 4, "priority_score": 4}).to_csv(a.out, index=False)

    top = ranked[ranked["flagged_for_review"]]
    print(f"Scored {len(ranked)} customers. Flagged {len(top)} ({a.capacity:.0%}). Model: {bundle['name']}.")
    print(f"Pilot arms: {top['pilot_arm'].value_counts().to_dict()}")
    if c.TARGET in ranked.columns:
        print(f"Back-test on public data: {int(top[c.TARGET].sum())} of {len(top)} flagged customers churned "
              f"({top[c.TARGET].mean():.1%}) vs {ranked[c.TARGET].mean():.1%} overall.")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
