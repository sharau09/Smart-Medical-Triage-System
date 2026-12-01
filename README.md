# Synthetic Vital-Sign Classification Demo

A one-file Streamlit teaching project that demonstrates a scikit-learn classification workflow using randomly generated vital-sign-like features and deliberately simplified synthetic labels.

## What is implemented
- Generates a reproducible artificial dataset in memory.
- Creates labels using a simple rule over synthetic oxygen-saturation and heart-rate values.
- Trains a Random Forest classifier and reports holdout accuracy on that generated rule.
- Lets a user explore how feature values affect the toy classifier output.

## Run
```bash
pip install -r requirements.txt
streamlit run medical_triage_app.py
```

## Safety and limitations
This is **not** a medical triage system, diagnostic tool, patient-prioritization system, or clinical decision-support product. The data are randomly generated and the labels are artificial. Holdout accuracy only measures how well the model reproduces the synthetic rule; it says nothing about clinical safety or medical validity. Never use the output to make decisions about a real person. For urgent symptoms, contact local emergency services or a qualified healthcare professional.

## Stack
Python · NumPy · Pandas · scikit-learn · Streamlit

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
