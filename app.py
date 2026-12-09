import json
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Lymphoma Risk Predictor",
    page_icon="🩺",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load("risk_level_model.pkl")


with open("model_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

model = load_model()


st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8F6FC;
    }
    h1, h2, h3 {
        color: #4B3265;
    }
    div.stButton > button {
        background-color: #4B3265;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 12px 30px;
    }
    div.stButton > button:hover {
        background-color: #9673B9;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("Hodgkin Lymphoma Risk Predictor")
st.markdown("### AI-Powered Healthcare Classification")
st.write(
    "Enter the patient information below "
    "to generate an experimental risk classification."
)

st.divider()

inputs = {}
left_column, right_column = st.columns(2)
feature_columns = list(metadata.keys())

for index, feature in enumerate(feature_columns):
    current_column = left_column if index % 2 == 0 else right_column

    with current_column:
        feature_info = metadata[feature]

        if feature_info["type"] == "categorical":
            inputs[feature] = st.selectbox(
                feature,
                feature_info["options"]
            )
        else:
            inputs[feature] = st.number_input(
                feature,
                min_value=int(feature_info["min"]),
                max_value=int(feature_info["max"]),
                value=int(feature_info["default"]),
                step=1
            )

st.divider()

if st.button("Predict Risk Level", use_container_width=True):
    input_data = pd.DataFrame([inputs])
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Low":
        st.success("Predicted Risk Level: LOW")
    elif prediction == "Medium":
        st.warning("Predicted Risk Level: MEDIUM")
    else:
        st.error("Predicted Risk Level: HIGH")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        class_names = model.classes_

        st.write("### Prediction Probabilities")

        for class_name, probability in zip(class_names, probabilities):
            st.write(f"**{class_name}: {probability * 100:.2f}%**")
            st.progress(float(probability))

st.divider()

st.caption(
    "Educational machine learning project using SEER data. "
    "Predictions are experimental and are not medical diagnoses "
    "or validated clinical risk assessments."
)
