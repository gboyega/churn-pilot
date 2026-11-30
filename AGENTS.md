# Conventions
- Python 3.10+, pandas and scikit-learn only. Keep the pipeline as three scripts plus `common.py`.
- Run order: `train_evaluate.py`, `score_batch.py`, `make_report.py`. Rerun all three after any change and check `outputs/RESULTS.md`.
- Never use gender (or other protected attributes) as a model input or reason code. Use it only in the fairness audit.
- Split before fitting anything. Fit value-tier cutoffs on training data only.
- The tool must never send a customer message. Keep the `required_human_step` column.
- Report metrics on the held-out test set. State limits plainly: public non-Nigerian data, one snapshot, no intervention history.
- Next stages: CLV prioritisation (needs revenue and transaction data), then personalised recommendations (needs logged outcomes).

## Web UI
- `app.py` is a Streamlit front end over `score_batch.score()`. Keep scoring logic out of the UI. Use plain-English labels. Keep the human-approval gate and control-group block.
- Smoke test: `streamlit.testing.v1.AppTest.from_file("app.py").run()` must raise no exceptions.
