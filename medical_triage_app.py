"""Synthetic-data demonstration of a simple vital-sign classification workflow.

Not suitable for clinical use, diagnosis, or patient triage.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

st.set_page_config(page_title='Synthetic Vital-Sign ML Demo', layout='centered')
st.title('🧪 Synthetic Vital-Sign Classification Demo')
st.error('EDUCATIONAL ONLY — this app uses randomly generated synthetic data and arbitrary teaching labels. It is not clinically validated and must never be used to assess, prioritize, or make decisions about a real patient.')
st.caption('The model learns a deliberately simplified label rule based on generated oxygen and heart-rate values. The score is not a medical urgency score.')

@st.cache_resource
def train_demo():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        'Age': rng.integers(1, 90, 600),
        'Heart_Rate': rng.integers(50, 150, 600),
        'BP_Systolic': rng.integers(90, 180, 600),
        'Temperature_F': rng.uniform(96, 104, 600),
        'Oxygen_Level': rng.integers(80, 100, 600),
        'Chest_Pain': rng.integers(0, 2, 600),
        'Shortness_Breath': rng.integers(0, 2, 600),
        'Diabetes': rng.integers(0, 2, 600),
        'Hypertension': rng.integers(0, 2, 600),
    })
    conditions = [(frame.Oxygen_Level < 88) | (frame.Heart_Rate > 120), frame.Oxygen_Level.between(88, 92)]
    frame['Synthetic_Label'] = np.select(conditions, ['High', 'Medium'], default='Low')
    features = frame.drop(columns='Synthetic_Label')
    encoder = LabelEncoder()
    labels = encoder.fit_transform(frame['Synthetic_Label'])
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)
    model = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return model, encoder, list(features.columns), score

model, encoder, feature_names, holdout_accuracy = train_demo()
st.caption(f'Toy synthetic-data holdout accuracy: {holdout_accuracy:.1%} — this measures reproduction of the generated rule only.')
st.subheader('Explore the synthetic model')
with st.form('demo_input'):
    age = st.slider('Age', 1, 90, 35)
    heart_rate = st.slider('Heart rate (bpm)', 50, 150, 80)
    bp = st.slider('Systolic blood pressure (mmHg)', 90, 180, 120)
    temp = st.slider('Temperature (°F)', 96.0, 104.0, 98.6)
    oxygen = st.slider('Oxygen saturation (%)', 80, 100, 97)
    chest_pain = st.selectbox('Chest pain present (synthetic feature)', [0, 1])
    breath = st.selectbox('Shortness of breath present (synthetic feature)', [0, 1])
    diabetes = st.selectbox('Diabetes (synthetic feature)', [0, 1])
    hyper = st.selectbox('Hypertension (synthetic feature)', [0, 1])
    submitted = st.form_submit_button('Run toy classification')
if submitted:
    patient = pd.DataFrame([[age, heart_rate, bp, temp, oxygen, chest_pain, breath, diabetes, hyper]], columns=feature_names)
    predicted = encoder.inverse_transform(model.predict(patient))[0]
    st.info(f'Synthetic label predicted: {predicted}')
    st.write('This output only demonstrates a classifier trained on artificial labels. It has no clinical meaning.')
    st.write('For real symptoms or urgent concerns, contact a qualified healthcare professional or local emergency services.')
