import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Shale Safe Bearing Capacity (qa) ML Predictor", page_icon="🏗️", layout="centered")

bundle = joblib.load("best_bc_model.pkl")
model = bundle["model"]
model_name = bundle["model_name"]
features = bundle["features"]
medians = bundle["feature_medians"]
equation = bundle["equation"]

st.title("Shale Safe Bearing Capacity Predictor")
st.markdown(
    f"Enter the 4 laboratory geotechnical index and compaction properties below to predict **Shale Safe Bearing Capacity, qa (kPa)** "
    f"using our validated **{model_name}** model (Validation R² = 0.8210, RMSE = 0.2563 kPa)."
)

with st.expander("View Validated Model Equation"):
    st.code(equation, language="text")

col1, col2 = st.columns(2)
with col1:
    mc = st.number_input("Moisture Content, MC (%)", value=float(round(medians["MC"], 3)), step=0.1)
    pi = st.number_input("Plasticity Index, PI (%)", value=float(round(medians["PI"], 3)), step=0.1)
with col2:
    ls = st.number_input("Linear Shrinkage, LS (%)", value=float(round(medians["LS"], 3)), step=0.1)
    mdd = st.number_input("Maximum Dry Density, MDD (Mg/m³)", value=float(round(medians["MDD"], 3)), step=0.01)

if st.button("Predict Shale Safe Bearing Capacity (kPa)", type="primary", use_container_width=True):
    input_df = pd.DataFrame([[mc, pi, ls, mdd]], columns=features)
    pred_qa = float(np.ravel(model.predict(input_df))[0])

    st.success(f"### Predicted Shale Safe Bearing Capacity (qa): {pred_qa:.2f} kPa")
    if pred_qa < 100.0:
        st.warning("**Foundation Assessment:** Low Safe Bearing Capacity (< 100 kPa) — Consider wider strip/raft footing or shale subgrade stabilization.")
    elif pred_qa < 150.0:
        st.info("**Foundation Assessment:** Moderate Safe Bearing Capacity (100 – 150 kPa) — Suitable for light-to-moderate shallow foundations with standard settlement checks.")
    else:
        st.success("**Foundation Assessment:** Good Safe Bearing Capacity (> 150 kPa) — Competent shale bearing stratum for shallow foundations.")
