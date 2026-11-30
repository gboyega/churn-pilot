"""Write outputs/RESULTS.md from the CSV/JSON files produced by the other scripts."""
import json
import pandas as pd
import common as c


def md(df, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = ["| " + " | ".join(fmt.get(col, str)(v) if pd.notna(v) else "n/a" for col, v in r.items()) + " |" for _, r in df.iterrows()]
    return head + "\n".join(rows) + "\n"


pct = lambda v: f"{v:.1%}"
f3 = lambda v: f"{v:.3f}"
meta = json.loads((c.OUT / "run_summary.json").read_text())
comp = pd.read_csv(c.OUT / "model_comparison.csv")
lift = pd.read_csv(c.OUT / "lift_by_decile.csv")
fair = pd.read_csv(c.OUT / "fairness_slices.csv")
ranked = pd.read_csv(c.OUT / "ranked_review_list.csv")
top = ranked[ranked["flagged_for_review"]]

cc = comp[["model", "roc_auc", "pr_auc", "precision@10%", "recall@10%", "lift@10%", "precision@20%", "recall@20%"]]
cfmt = {k: f3 for k in ["roc_auc", "pr_auc"]} | {k: pct for k in ["precision@10%", "recall@10%", "precision@20%", "recall@20%"]} | {"lift@10%": lambda v: f"{v:.1f}x"}
lf = lift[["decile", "customers", "churned", "avg_predicted", "actual_rate", "cumulative_share"]]
lfmt = {"avg_predicted": pct, "actual_rate": pct, "cumulative_share": pct, "decile": lambda v: str(int(v)), "customers": lambda v: str(int(v)), "churned": lambda v: str(int(v))}
ff = fair.copy()
ffmt = {"customers": lambda v: str(int(v)), "flag_rate": pct, "actual_churn": pct, "precision": pct, "recall": pct}

text = f"""# Churn-risk pilot: results from the public dataset

Data: Bank Customer Churn dataset (Kaggle, gauravtopre), {meta['rows']:,} customers, churn rate {meta['churn_rate_all']:.2%}.
Split: {meta['train']:,} train / {meta['test']:,} held-out test (stratified, seed {meta['seed']}). All results below are on the held-out test set.
Pilot model: **{meta['chosen_model']}** (boosting adds {meta['pr_auc_gain_boosting_over_lr']:.3f} PR-AUC; the rule is to switch only above 0.05, so the explainable model wins).

## 1. Model comparison
{md(cc, cfmt)}
The rule baseline uses the three Milestone 1 flags (inactive, aged 45–60, 3+ products). It is a strong benchmark, so the model's gain is modest.

## 2. Capacity view: who to contact if staff can handle {meta['capacity_fraction']:.0%} of customers
Flagged {len(top)} of {len(ranked):,} customers. {int(top['churn'].sum())} of them churned ({top['churn'].mean():.1%}) against {ranked['churn'].mean():.1%} overall. Back-test only: on the public data the churn outcome is known.

## 3. Lift by risk decile (1 = highest predicted risk)
{md(lf, lfmt)}
## 4. Fairness audit at the same threshold
Gender is **not** a model input. It is used here only to audit outcomes. Differences in flag rate follow differences in actual churn, which is not proof that treatment is fair.
{md(ff, ffmt)}
Small groups (for example ages 65+ with 47 customers) give unreliable rates.

## 5. What these results do not show
- The data covers France, Germany and Spain. It says nothing yet about Nigerian customers.
- It is one snapshot. It cannot show whether the model warns early enough, only who looks like a churner.
- No intervention history exists, so it cannot show whether outreach prevents churn. The control group in the ranked list exists to measure that in the pilot.
"""
(c.OUT / "RESULTS.md").write_text(text)
print("wrote", c.OUT / "RESULTS.md")
