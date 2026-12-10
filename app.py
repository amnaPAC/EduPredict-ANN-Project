
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# Load saved files
model = tf.keras.models.load_model("EduPredict_ANN_Model.keras")
scaler = joblib.load("EduPredict_Scaler.pkl")
encoder = joblib.load("EduPredict_LabelEncoder.pkl")

# Page settings
st.set_page_config(
    page_title="EduPredict",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 EduPredict")
st.subheader("Student Academic Performance Prediction")
st.write(
    "An Artificial Neural Network (ANN) based system "
    "to predict student academic outcomes."
)

st.info("Enter student information below to predict the academic outcome.")

# Feature names and default values
features = [
    ("Marital Status", 1, 1),
    ("Application mode", 17, 1),
    ("Application order", 5, 1),
    ("Course", 171, 1),
    ("Daytime/evening attendance", 1, 1),
    ("Previous qualification", 1, 1),
    ("Previous qualification (grade)", 122, 0.1),
    ("Nacionality", 1, 1),
    ("Mother's qualification", 19, 1),
    ("Father's qualification", 12, 1),
    ("Mother's occupation", 5, 1),
    ("Father's occupation", 9, 1),
    ("Admission grade", 127.3, 0.1),
    ("Displaced", 1, 1),
    ("Educational special needs", 0, 1),
    ("Debtor", 0, 1),
    ("Tuition fees up to date", 1, 1),
    ("Gender", 1, 1),
    ("Scholarship holder", 0, 1),
    ("Age at enrollment", 20, 1),
    ("International", 0, 1),
    ("Curricular units 1st sem (credited)", 0, 1),
    ("Curricular units 1st sem (enrolled)", 0, 1),
    ("Curricular units 1st sem (evaluations)", 0, 1),
    ("Curricular units 1st sem (approved)", 0, 1),
    ("Curricular units 1st sem (grade)", 0, 0.1),
    ("Curricular units 1st sem (without evaluations)", 0, 1),
    ("Curricular units 2nd sem (credited)", 0, 1),
    ("Curricular units 2nd sem (enrolled)", 0, 1),
    ("Curricular units 2nd sem (evaluations)", 0, 1),
    ("Curricular units 2nd sem (approved)", 0, 1),
    ("Curricular units 2nd sem (grade)", 0, 0.1),
    ("Curricular units 2nd sem (without evaluations)", 0, 1),
    ("Unemployment rate", 10.8, 0.01),
    ("Inflation rate", 1.4, 0.01),
    ("GDP", 1.74, 0.01)
]

st.header("📝 Student Information")

with st.form("student_form"):
    student_data = {}

    col1, col2 = st.columns(2)

    for i, (name, default, step) in enumerate(features):
        with (col1 if i % 2 == 0 else col2):
            student_data[name] = st.number_input(
                name,
                value=float(default),
                step=float(step)
            )

    submitted = st.form_submit_button(
        "Predict Student Result",
        use_container_width=True
    )

if submitted:
    input_data = pd.DataFrame(
        [[student_data[name] for name, _, _ in features]],
        columns=[name for name, _, _ in features]
    )

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data, verbose=0)

    predicted_class = np.argmax(prediction, axis=1)[0]
    result = encoder.inverse_transform([predicted_class])[0]

    st.header("📊 Prediction Result")

    if result == "Graduate":
        st.success("Predicted Result: Graduate")
    elif result == "Dropout":
        st.warning("Predicted Result: Dropout")
    else:
        st.info("Predicted Result: Enrolled")

    st.subheader("Prediction Probabilities")

    probabilities = prediction[0]

    for class_name, probability in zip(
        encoder.classes_,
        probabilities
    ):
        st.write(f"**{class_name}: {probability * 100:.2f}%**")
        st.progress(float(probability))

    st.caption(
        "Prediction is based on the trained ANN model "
        "and the information entered."
    )

st.divider()
st.caption("EduPredict | Artificial Neural Network Project")
