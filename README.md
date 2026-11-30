# Churn-risk pilot (Stage 1 prototype)

Prototype of the solution recommended in the MBA 8472 CA submission: a human-controlled churn-risk decision-support pilot. A predictive model ranks customers, gives reason codes, adds a simple customer-value tier, and sets up a control group. It never contacts anyone.

Data: [Bank Customer Churn dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) (Kaggle, gauravtopre), included as `data/Bank_Customer_Churn_Prediction.csv`. It covers France, Germany and Spain. It is an educational proxy, not Nigerian bank data.

## Run
```
pip install -r requirements.txt
python train_evaluate.py    # compares models, writes metrics, lift and fairness slices, saves the pilot model
python score_batch.py       # writes outputs/ranked_review_list.csv   (--input new.csv, --capacity 0.05)
python make_report.py       # writes outputs/RESULTS.md from the files above
```

## How it maps to the submission
| Design point (Table 9) | Where it lives |
|---|---|
| Daily-batch pilot, no real-time integration | `score_batch.py` reads a file and writes a file |
| Reason codes beside every score | `reason_codes()` in `score_batch.py` (logistic regression contributions) |
| Alert threshold set by contact capacity | `CAPACITY_FRACTION` in `common.py`, or `--capacity` |
| Customer-value tier in the Stage 1 ranking | `value_tier()` and `TIER_WEIGHT` in `common.py` (balance terciles as a proxy) |
| Control group of untreated at-risk customers | `pilot_arm` column; `CONTROL_SHARE` in `common.py` |
| One human approval before any customer message | `required_human_step` column |
| Fairness checks | `outputs/fairness_slices.csv`; gender is excluded from the model and used only for the audit |
| Monitor precision and recall | `outputs/model_comparison.csv`, `outputs/lift_by_decile.csv` |

## Settings to review before real use
- `TIER_WEIGHT` (1.0 / 0.7 / 0.4) is an assumption. Agree it with the bank's finance team.
- `CAPACITY_FRACTION` (10%) and `CONTROL_SHARE` (20%) are placeholders for the bank's real contact capacity and trial design.
- `country` is a model input here only because the dataset has it. Drop it for a single-country bank.

## Limits
- The data shows associations in one snapshot. It cannot show early warning or whether outreach prevents churn. The control group measures the second point in the pilot.
- Retrain and validate on the bank's own customer data before any live use. Comply with the Nigeria Data Protection Act 2023.
- Later stages (not built): CLV prioritisation needs revenue and transaction data. Personalised recommendations need logged intervention outcomes.

## Working on this with Claude Code or Codex
Both tools read the repo. `AGENTS.md` holds the conventions, and `CLAUDE.md` points to it.

## Web interface (for non-technical users)

Run `./start.sh` (Mac/Linux) or double-click `start.bat` (Windows). A browser page opens at http://localhost:8501.
Tabs: 1 Who to review, 2 Decide (approve / skip / escalate, with a downloadable decision log), 3 How well it works, 4 Fairness check, 5 Read me.
Sidebar: demo data or upload your own CSV, capacity and comparison-group sliders, reviewer name.
The page never contacts customers. Control-group customers cannot be approved for outreach. The decision log lives only in the browser session, so download it.
