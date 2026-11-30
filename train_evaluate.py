"""Train and compare models, write metrics, lift table and fairness slices."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

import common as c


def topk_metrics(y, score, frac):
    k = max(1, int(round(len(y) * frac)))
    order = np.argsort(-score, kind="stable")[:k]
    hit = y.iloc[order].sum()
    return {"k": k, "precision": float(hit / k), "recall": float(hit / y.sum()),
            "lift": float((hit / k) / y.mean())}


def rule_score(df):
    """Simple baseline: count of three risk flags found in Milestone 1."""
    return ((df["active_member"] == 0).astype(int)
            + df["age"].between(45, 60).astype(int)
            + (df["products_number"] >= 3).astype(int)
            + 0.001 * df["age"] / 100)   # tiny tie-break


def main():
    c.OUT.mkdir(exist_ok=True)
    raw = c.load()
    df = c.engineer(raw)
    train, test = train_test_split(df, test_size=c.TEST_SIZE, stratify=df[c.TARGET], random_state=c.SEED)
    ytr, yte = train[c.TARGET], test[c.TARGET]

    lr = make_pipeline(c.make_preprocessor(), LogisticRegression(max_iter=2000, C=1.0))
    gb = make_pipeline(c.make_preprocessor(), HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=c.SEED))
    lr.fit(train[c.FEATURES], ytr)
    gb.fit(train[c.FEATURES], ytr)

    scores = {
        "Rule baseline (3 flags)": rule_score(test).values,
        "Logistic regression": lr.predict_proba(test[c.FEATURES])[:, 1],
        "Gradient boosting": gb.predict_proba(test[c.FEATURES])[:, 1],
    }
    rows = []
    for name, s in scores.items():
        row = {"model": name, "roc_auc": roc_auc_score(yte, s), "pr_auc": average_precision_score(yte, s)}
        for f in (0.05, 0.10, 0.20):
            m = topk_metrics(yte.reset_index(drop=True), s, f)
            row.update({f"precision@{int(f*100)}%": m["precision"], f"recall@{int(f*100)}%": m["recall"], f"lift@{int(f*100)}%": m["lift"]})
        rows.append(row)
    comp = pd.DataFrame(rows)
    comp.to_csv(c.OUT / "model_comparison.csv", index=False)

    # Pilot model: logistic regression unless boosting adds a clear PR-AUC gain.
    gain = comp.set_index("model").loc["Gradient boosting", "pr_auc"] - comp.set_index("model").loc["Logistic regression", "pr_auc"]
    chosen_name = "Gradient boosting" if gain > 0.05 else "Logistic regression"
    explainable = chosen_name == "Logistic regression"

    # Lift table on the chosen LR scores (deciles)
    p = scores["Logistic regression"]
    d = pd.DataFrame({"p": p, "y": yte.values})
    d["decile"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    lift = d.groupby("decile", observed=True).agg(customers=("y", "size"), churned=("y", "sum"), avg_predicted=("p", "mean")).reset_index()
    lift["actual_rate"] = lift["churned"] / lift["customers"]
    lift["share_of_all_churners"] = lift["churned"] / lift["churned"].sum()
    lift["cumulative_share"] = lift["share_of_all_churners"].cumsum()
    lift.to_csv(c.OUT / "lift_by_decile.csv", index=False)

    # Fairness slices at the pilot capacity threshold (LR scores)
    k = max(1, int(round(len(test) * c.CAPACITY_FRACTION)))
    cut = np.sort(p)[::-1][k - 1]
    t = test.copy()
    t["flag"] = (p >= cut).astype(int)
    t["p"] = p
    frames = []
    for col in ("gender", "country", "age_band"):
        g = t.groupby(col).apply(lambda x: pd.Series({
            "customers": len(x), "flag_rate": x["flag"].mean(), "actual_churn": x[c.TARGET].mean(),
            "precision": x.loc[x["flag"] == 1, c.TARGET].mean() if x["flag"].sum() else np.nan,
            "recall": x.loc[x[c.TARGET] == 1, "flag"].mean() if x[c.TARGET].sum() else np.nan}), include_groups=False).reset_index()
        g.insert(0, "slice", col)
        g = g.rename(columns={col: "group"})
        frames.append(g)
    fair = pd.concat(frames, ignore_index=True)
    fair.to_csv(c.OUT / "fairness_slices.csv", index=False)

    cuts = c.value_cutoffs(train)
    final = lr if explainable else gb
    joblib.dump({"model": final, "name": chosen_name, "explainable": explainable, "value_cuts": cuts,
                 "test_index": test.index.tolist(), "capacity_fraction": c.CAPACITY_FRACTION}, c.OUT / "pilot_model.joblib")

    meta = {"rows": int(len(df)), "train": int(len(train)), "test": int(len(test)),
            "churn_rate_all": float(df[c.TARGET].mean()), "churn_rate_test": float(yte.mean()),
            "chosen_model": chosen_name, "pr_auc_gain_boosting_over_lr": float(gain),
            "capacity_fraction": c.CAPACITY_FRACTION, "flagged_in_test": int(k), "value_cutoffs": cuts, "seed": c.SEED}
    (c.OUT / "run_summary.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(comp.round(3).to_string(index=False)); print(); print(lift.round(3).to_string(index=False)); print(); print(fair.round(3).to_string(index=False)); print(meta)


if __name__ == "__main__":
    main()
