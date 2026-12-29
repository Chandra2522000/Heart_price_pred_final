
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------
MODEL_PATH = "heart_disease_prediction_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# -----------------------------------
# HEADER
# -----------------------------------
st.title("❤️ Heart Disease Prediction System")

st.markdown("""
This application uses a trained **Gradient Boosting Machine
Learning model** to predict the presence of heart disease
based on patient health-related information.
""")

st.divider()

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("About the Project")

st.sidebar.write("""
**Project:** Heart Disease Prediction

**Algorithm:** Gradient Boosting

**Dataset:** 180 patient records

**Features:** 13 health-related variables

**Model:** Trained ML pipeline
""")

st.sidebar.info(
    "This application is an educational prototype, "
    "not a medical diagnostic tool."
)

# -----------------------------------
# INPUT FORM
# -----------------------------------
st.subheader("Enter Patient Information")

with st.form("heart_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Personal Information")

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=55
        )

        sex = st.selectbox(
            "Sex",
            options=[0, 1],
            format_func=lambda x:
                "Female" if x == 0 else "Male"
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=0,
            value=130
        )

        cholesterol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=0,
            value=245
        )

    with col2:
        st.markdown("#### Clinical Information")

        chest_pain = st.selectbox(
            "Chest Pain Type",
            [1, 2, 3, 4]
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x:
                "No" if x == 0 else "Yes"
        )

        resting_ekg = st.selectbox(
            "Resting ECG Results",
            [0, 1, 2]
        )

        max_hr = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=0,
            value=157
        )

    with col3:
        st.markdown("#### Exercise & Other Information")

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            [0, 1],
            format_func=lambda x:
                "No" if x == 0 else "Yes"
        )

        oldpeak = st.number_input(
            "Oldpeak (ST Depression)",
            min_value=0.0,
            value=0.6,
            step=0.1
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            [1, 2, 3]
        )

        vessels = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thal",
            [
                "normal",
                "fixed_defect",
                "reversible_defect"
            ]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=True
    )

# -----------------------------------
# PREDICTION
# -----------------------------------
if submitted:

    # Prepare model input
    input_data = {
        "slope_of_peak_exercise_st_segment": slope,
        "resting_blood_pressure": resting_bp,
        "chest_pain_type": chest_pain,
        "num_major_vessels": vessels,
        "fasting_blood_sugar_gt_120_mg_per_dl": fasting_bs,
        "resting_ekg_results": resting_ekg,
        "serum_cholesterol_mg_per_dl": cholesterol,
        "oldpeak_eq_st_depression": oldpeak,
        "sex": sex,
        "age": age,
        "max_heart_rate_achieved": max_hr,
        "exercise_induced_angina": exercise_angina,
        "thal_fixed_defect": int(thal == "fixed_defect"),
        "thal_normal": int(thal == "normal"),
        "thal_reversible_defect": int(
            thal == "reversible_defect"
        )
    }

    input_df = pd.DataFrame([input_data])

    # Match the exact training feature order
    feature_names = list(model.feature_names_in_)
    input_df = input_df[feature_names]

    # Generate prediction
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    disease_probability = probabilities[1] * 100
    no_disease_probability = probabilities[0] * 100

    st.divider()
    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.error(
                "Model Prediction: Heart Disease Present"
            )
        else:
            st.success(
                "Model Prediction: No Heart Disease Detected"
            )

    with result_col2:
        st.metric(
            "Model Probability for Heart Disease",
            f"{disease_probability:.2f}%"
        )

    st.markdown("### Prediction Probability")

    probability_df = pd.DataFrame({
        "Category": [
            "No Heart Disease",
            "Heart Disease"
        ],
        "Probability (%)": [
            no_disease_probability,
            disease_probability
        ]
    })

    st.bar_chart(
        probability_df.set_index("Category")
    )

    st.caption(
        "These are model-generated probabilities, "
        "not clinically calibrated individual risk estimates."
    )

    st.warning(
        "This prediction is for educational purposes only. "
        "It cannot diagnose or rule out heart disease. "
        "Consult a qualified healthcare professional "
        "for medical assessment."
    )

# -----------------------------------
# FOOTER
# -----------------------------------
st.divider()

st.caption(
    "Heart Disease Prediction | Machine Learning Project | "
    "Gradient Boosting"
)
