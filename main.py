
import streamlit as st
import pandas as pd

from src.data import (
    FEATURE_COLUMNS,
    validate_dataset,
    clean_dataset,
    split_dataset
)
from src.model import train_model, predict
from src.evaluation import calculate_metrics

st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Score Predictor")
st.write("Machine Learning Based Student Score Prediction")

uploaded_file = st.file_uploader(
    "Upload Student Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        validate_dataset(df)
        df = clean_dataset(df)

        X_train, X_test, y_train, y_test, train_ids, test_ids = split_dataset(df)

        model = train_model(X_train, y_train)
        predictions = predict(model, X_test)
        metrics = calculate_metrics(y_test, predictions)

        st.success("Model trained successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10))

        st.subheader("Model Performance")

        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", round(metrics["mae"], 2))
        c2.metric("MSE", round(metrics["mse"], 2))
        c3.metric("R2 Score", round(metrics["r2_score"], 3))

        st.divider()
        st.subheader("Predict Student Score")

        with st.form("prediction_form"):
            study = st.number_input("Study Hours Per Week", 0, 100, 14)
            attendance = st.number_input("Attendance Percentage", 0, 100, 92)
            previous = st.number_input("Previous Exam Score", 0, 100, 78)
            assignments = st.number_input("Assignments Completed", 0, 100, 9)
            sleep = st.number_input("Sleep Hours", 0, 24, 7)

            submit = st.form_submit_button("Predict Score")

        if submit:
            student = pd.DataFrame([{
                "study_hours_per_week": study,
                "attendance_percentage": attendance,
                "previous_exam_score": previous,
                "assignments_completed": assignments,
                "sleep_hours": sleep
            }], columns=FEATURE_COLUMNS)

            result = predict(model, student)[0]

            st.success(f"Predicted Final Score: {result:.2f}")

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Please upload your student_scores.csv file.")
