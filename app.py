import streamlit as st
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="AdaBoost Regressor",
    layout="wide"
)

# =========================================
# LOAD CSS
# =========================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# =========================================
# TITLE
# =========================================

st.markdown("""
<div class="card">
<h1>AdaBoost Regression</h1>
<p>Insurance Charges Prediction</p>
</div>
""", unsafe_allow_html=True)

# =========================================
# LOAD DATA
# =========================================

df = pd.read_csv("insurance.csv")

df.columns = df.columns.str.lower()

# =========================================
# DATASET PREVIEW
# =========================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)

st.markdown("</div>", unsafe_allow_html=True)

# =========================================
# EDA
# =========================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Charges Distribution")

fig1, ax1 = plt.subplots()

sns.histplot(
    df["charges"],
    kde=True,
    ax=ax1
)

st.pyplot(fig1)

st.markdown("</div>", unsafe_allow_html=True)

# =========================================
# ENCODING
# =========================================

encoded_df = df.copy()

label_encoders = {}

for col in ["sex", "smoker", "region"]:

    le = LabelEncoder()

    encoded_df[col] = le.fit_transform(
        encoded_df[col]
    )

    label_encoders[col] = le

# =========================================
# FEATURES & TARGET
# =========================================

X = encoded_df.drop(columns=["charges"])

y = encoded_df["charges"]

# =========================================
# SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# SCALING
# =========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================================
# MODEL
# =========================================

base_model = DecisionTreeRegressor(max_depth=4)

model = AdaBoostRegressor(
    estimator=base_model,
    n_estimators=200,
    learning_rate=0.5,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================
# PREDICTIONS
# =========================================

y_pred = model.predict(X_test)

# =========================================
# METRICS
# =========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

# =========================================
# METRICS DISPLAY
# =========================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("MAE", f"{mae:.2f}")

c2.metric("RMSE", f"{rmse:.2f}")

c3.metric("R² Score", f"{r2:.3f}")

st.markdown("</div>", unsafe_allow_html=True)

# =========================================
# USER INPUTS
# =========================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Predict Insurance Charges")

age = st.slider(
    "Age",
    18,
    100,
    30
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

bmi = st.slider(
    "BMI",
    10.0,
    50.0,
    25.0
)

children = st.slider(
    "Children",
    0,
    10,
    0
)

smoker = st.selectbox(
    "Smoker",
    ["yes", "no"]
)

region = st.selectbox(
    "Region",
    [
        "northeast",
        "northwest",
        "southeast",
        "southwest"
    ]
)

# =========================================
# ENCODE INPUT
# =========================================

sex_encoded = label_encoders["sex"].transform([sex])[0]

smoker_encoded = label_encoders["smoker"].transform([smoker])[0]

region_encoded = label_encoders["region"].transform([region])[0]

# =========================================
# PREDICT
# =========================================

if st.button("Predict"):

    input_data = pd.DataFrame([[
        age,
        sex_encoded,
        bmi,
        children,
        smoker_encoded,
        region_encoded
    ]], columns=X.columns)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    st.markdown(
        f'''
        <div class="prediction-box">
        Predicted Charges: ${prediction:.2f}
        </div>
        ''',
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)