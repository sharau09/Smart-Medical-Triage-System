import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Smart Medical Triage System",
    layout="centered"
)

st.title("🚑 Smart Medical Triage & Risk Prioritization System")
st.write("AI-assisted decision support (No diagnosis)")

# -----------------------------
# DATASET CREATION
# -----------------------------
np.random.seed(42)

data = {
    "Age": np.random.randint(1, 90, 300),
    "Heart_Rate": np.random.randint(50, 150, 300),
    "BP_Systolic": np.random.randint(90, 180, 300),
    "Temperature": np.random.uniform(96, 104, 300),
    "Oxygen_Level": np.random.randint(80, 100, 300),
    "Chest_Pain": np.random.randint(0, 2, 300),
    "Shortness_Breath": np.random.randint(0, 2, 300),
    "Diabetes": np.random.randint(0, 2, 300),
    "Hypertension": np.random.randint(0, 2, 300),
}

df = pd.DataFrame(data)

# -----------------------------
# TARGET CREATION
# -----------------------------
conditions = [
    (df["Oxygen_Level"] < 88) | (df["Heart_Rate"] > 120),
    (df["Oxygen_Level"].between(88, 92)),
    (df["Oxygen_Level"] > 92)
]

choices = ["High", "Medium", "Low"]

df["Risk_Level"] = np.select(conditions, choices, default="Low")

df["Urgency_Score"] = (
    (100 - df["Oxygen_Level"]) +
    (df["Heart_Rate"] / 2) +
    (df["Chest_Pain"] * 20)
)

# -----------------------------
# ENCODING
# -----------------------------
encoder = LabelEncoder()
df["Risk_Encoded"] = encoder.fit_transform(df["Risk_Level"])

# -----------------------------
# MODEL TRAINING
# -----------------------------
X = df.drop(["Risk_Level", "Risk_Encoded", "Urgency_Score"], axis=1)
y_class = df["Risk_Encoded"]
y_reg = df["Urgency_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

risk_model = RandomForestClassifier(n_estimators=200, random_state=42)
risk_model.fit(X_train, y_train)

urgency_model = RandomForestRegressor(n_estimators=200, random_state=42)
urgency_model.fit(X_train, y_reg.loc[X_train.index])

# -----------------------------
# USER INPUT
# -----------------------------
st.subheader("🧍 Enter Patient Details")

age = st.slider("Age", 1, 90)
heart_rate = st.slider("Heart Rate", 50, 150)
bp = st.slider("Systolic BP", 90, 180)
temp = st.slider("Temperature (°F)", 96.0, 104.0)
oxygen = st.slider("Oxygen Level (%)", 80, 100)
chest_pain = st.selectbox("Chest Pain", [0, 1])
breath = st.selectbox("Shortness of Breath", [0, 1])
diabetes = st.selectbox("Diabetes", [0, 1])
hyper = st.selectbox("Hypertension", [0, 1])

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Risk"):
    patient = pd.DataFrame([{
        "Age": age,
        "Heart_Rate": heart_rate,
        "BP_Systolic": bp,
        "Temperature": temp,
        "Oxygen_Level": oxygen,
        "Chest_Pain": chest_pain,
        "Shortness_Breath": breath,
        "Diabetes": diabetes,
        "Hypertension": hyper
    }])

    risk_pred = risk_model.predict(patient)
    urgency_pred = urgency_model.predict(patient)

    risk_label = encoder.inverse_transform(risk_pred)[0]

    st.subheader("🩺 Prediction Result")
    st.write("**Risk Level:**", risk_label)
    st.write("**Urgency Score:**", int(urgency_pred[0]))

    if risk_label == "High":
        st.error("🚨 Immediate Emergency Attention Required")
    elif risk_label == "Medium":
        st.warning("⚠ Monitor & Re-evaluate")
    else:
        st.success("✅ Routine Checkup")
