
import streamlit as st
import pandas as pd

from src.data import (
    FEATURE_COLUMNS,
    load_dataset,
    clean_dataset,
    split_dataset,
)
from src.model import train_model, predict
from src.evaluation import calculate_metrics

st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Score Prediction")
st.write("Predict student final examination scores using Machine Learning.")

uploaded_file = st.file_uploader(
    "Upload Student Dataset CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        dataframe = load_dataset(uploaded_file)
        clean_data = clean_dataset(dataframe)

        X_train, X_test, y_train, y_test, _, _ = split_dataset(clean_data)

        model = train_model(X_train, y_train)
        test_predictions = predict(model, X_test)
        metrics = calculate_metrics(y_test, test_predictions)

        st.success("Dataset loaded and model trained successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(dataframe.head(10))

        st.subheader("Model Performance")

        col1, col2, col3 = st.columns(3)
        col1.metric("MAE", round(metrics["mae"], 2))
        col2.metric("RMSE", round(metrics["mse"] ** 0.5, 2))
        col3.metric("R² Score", round(metrics["r2_score"], 3))

        st.divider()
        st.subheader("Predict Student Final Score")

        with st.form("prediction_form"):
            study_hours = st.number_input(
                "Study Hours Per Week", 0, 100, 14
            )
            attendance = st.number_input(
                "Attendance Percentage", 0, 100, 92
            )
            previous_score = st.number_input(
                "Previous Exam Score", 0, 100, 78
            )
            assignments = st.number_input(
                "Assignments Completed", 0, 100, 9
            )
            sleep_hours = st.number_input(
                "Sleep Hours Per Day", 0, 24, 7
            )

            submitted = st.form_submit_button("Predict Score")

        if submitted:
            student = pd.DataFrame([{
                "study_hours_per_week": study_hours,
                "attendance_percentage": attendance,
                "previous_exam_score": previous_score,
                "assignments_completed": assignments,
                "sleep_hours": sleep_hours
            }], columns=FEATURE_COLUMNS)

            result = float(predict(model, student)[0])

            st.success(f"Predicted Final Score: {result:.2f}")

    except Exception as error:
        st.error(f"Error: {error}")

else:
    st.info("Please upload your student_scores.csv dataset to start.")
