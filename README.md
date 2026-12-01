# Synthetic Vital-Sign Classification Demo

A Streamlit and scikit-learn teaching project that demonstrates a tabular classification workflow using generated vital-sign-like features and artificial labels. It is a machine-learning exercise, not a real medical triage product.

## Project overview
The app creates 600 reproducible synthetic records with age, heart rate, blood pressure, temperature, oxygen saturation and binary indicators. A Random Forest classifier learns deliberately simplified labels derived from oxygen and heart-rate rules.

## Workflow
1. Generate artificial records with a fixed random seed.
2. Create Low, Medium and High labels using explicit synthetic rules.
3. Encode labels and create a stratified train/test split.
4. Train a class-balanced Random Forest.
5. Display holdout accuracy for reproduction of the artificial rule.
6. Let users explore the predicted synthetic label for chosen inputs.

## Run locally
```bash
git clone https://github.com/sharau09/Smart-Medical-Triage-System.git
cd Smart-Medical-Triage-System
python -m venv .venv
```
Activate the environment, then:
```bash
pip install streamlit numpy pandas scikit-learn
streamlit run medical_triage_app.py
```

## Tech
Python · Streamlit · NumPy · Pandas · scikit-learn · Random Forest

## Safety and limitations
**Never use this project to assess, prioritize, diagnose or make decisions about a real patient.** The data and labels are synthetic and deliberately simplified. Accuracy measures reproduction of an artificial rule only; it is not clinical performance. The output is not a medical urgency score. For real symptoms or urgent concerns, contact a qualified healthcare professional or local emergency services.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
