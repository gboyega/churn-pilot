#!/usr/bin/env bash
cd "$(dirname "$0")"
pip install -r requirements.txt
[ -f outputs/pilot_model.joblib ] || python train_evaluate.py
streamlit run app.py
