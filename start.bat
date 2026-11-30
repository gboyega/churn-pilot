@echo off
cd /d "%~dp0"
pip install -r requirements.txt
if not exist outputs\pilot_model.joblib python train_evaluate.py
streamlit run app.py
