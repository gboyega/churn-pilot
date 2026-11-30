# Churn-risk pilot: results from the public dataset

Data: Bank Customer Churn dataset (Kaggle, gauravtopre), 10,000 customers, churn rate 20.37%.
Split: 8,000 train / 2,000 held-out test (stratified, seed 42). All results below are on the held-out test set.
Pilot model: **Logistic regression** (boosting adds 0.024 PR-AUC; the rule is to switch only above 0.05, so the explainable model wins).

## 1. Model comparison
| model | roc_auc | pr_auc | precision@10% | recall@10% | lift@10% | precision@20% | recall@20% |
|---|---|---|---|---|---|---|---|
| Rule baseline (3 flags) | 0.797 | 0.597 | 69.0% | 33.9% | 3.4x | 55.0% | 54.1% |
| Logistic regression | 0.838 | 0.662 | 79.0% | 38.8% | 3.9x | 59.0% | 58.0% |
| Gradient boosting | 0.853 | 0.687 | 81.5% | 40.0% | 4.0x | 61.5% | 60.4% |

The rule baseline uses the three Milestone 1 flags (inactive, aged 45–60, 3+ products). It is a strong benchmark, so the model's gain is modest.

## 2. Capacity view: who to contact if staff can handle 10% of customers
Flagged 200 of 2,000 customers. 135 of them churned (67.5%) against 20.3% overall. Back-test only: on the public data the churn outcome is known.

## 3. Lift by risk decile (1 = highest predicted risk)
| decile | customers | churned | avg_predicted | actual_rate | cumulative_share |
|---|---|---|---|---|---|
| 1 | 200 | 158 | 75.7% | 79.0% | 38.8% |
| 2 | 200 | 78 | 45.2% | 39.0% | 58.0% |
| 3 | 200 | 56 | 27.9% | 28.0% | 71.7% |
| 4 | 200 | 32 | 17.5% | 16.0% | 79.6% |
| 5 | 200 | 27 | 14.0% | 13.5% | 86.2% |
| 6 | 200 | 19 | 9.9% | 9.5% | 90.9% |
| 7 | 200 | 16 | 6.6% | 8.0% | 94.8% |
| 8 | 200 | 9 | 4.6% | 4.5% | 97.1% |
| 9 | 200 | 6 | 3.4% | 3.0% | 98.5% |
| 10 | 200 | 6 | 1.6% | 3.0% | 100.0% |

## 4. Fairness audit at the same threshold
Gender is **not** a model input. It is used here only to audit outcomes. Differences in flag rate follow differences in actual churn, which is not proof that treatment is fair.
| slice | group | customers | flag_rate | actual_churn | precision | recall |
|---|---|---|---|---|---|---|
| gender | Female | 930 | 10.6% | 25.1% | 85.9% | 36.5% |
| gender | Male | 1070 | 9.4% | 16.3% | 72.3% | 42.0% |
| country | France | 1021 | 6.8% | 17.1% | 81.2% | 32.0% |
| country | Germany | 504 | 18.8% | 30.0% | 76.8% | 48.3% |
| country | Spain | 475 | 7.6% | 17.1% | 80.6% | 35.8% |
| age_band | 30-39 | 860 | 2.1% | 10.7% | 66.7% | 13.0% |
| age_band | 40-44 | 329 | 4.9% | 24.9% | 100.0% | 19.5% |
| age_band | 45-54 | 308 | 41.2% | 46.8% | 77.2% | 68.1% |
| age_band | 55-64 | 125 | 29.6% | 48.0% | 86.5% | 53.3% |
| age_band | 65+ | 47 | 4.3% | 19.1% | 0.0% | 0.0% |
| age_band | <30 | 331 | 0.0% | 6.0% | n/a | 0.0% |

Small groups (for example ages 65+ with 47 customers) give unreliable rates.

## 5. What these results do not show
- The data covers France, Germany and Spain. It says nothing yet about Nigerian customers.
- It is one snapshot. It cannot show whether the model warns early enough, only who looks like a churner.
- No intervention history exists, so it cannot show whether outreach prevents churn. The control group in the ranked list exists to measure that in the pilot.
