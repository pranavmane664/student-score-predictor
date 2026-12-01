
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Student Score Analytics",
    page_icon="🎓",
    layout="wide"
)

FEATURES = [
    "study_hours_per_week",
    "attendance_percentage",
    "previous_exam_score",
    "assignments_completed",
    "sleep_hours"
]

# --------------------------------------------------
# PREMIUM DARK THEME
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081225 0%, #101b35 55%, #17152e 100%);
    color: #F1F5F9;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
[data-testid="stSidebar"] {
    background: #101a30;
}
h1, h2, h3 {
    color: #E8EEFF !important;
}
p, label, span {
    color: #D5DDF0;
}
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172746, #22204a);
    border: 1px solid #38466D;
    padding: 18px;
    border-radius: 14px;
}
div[data-testid="stMetric"] label {
    color: #AFC2E8 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #54E6E0 !important;
}
.stButton > button {
    background: linear-gradient(90deg, #7048E8, #12BFC5);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}
.stButton > button:hover {
    border: 1px solid #54E6E0;
    color: white;
}
div[data-testid="stForm"] {
    background: #14213B;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #35476B;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🎓 Student Score Analytics Dashboard")
st.caption("Machine Learning | Student Performance Analysis | Score Prediction")

st.markdown("---")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🎓 Navigation")
page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Executive Overview",
        "Student Data Analysis",
        "Model Performance",
        "Predict Student Score",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Upload your student dataset to start the analysis.")

# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------
uploaded_file = st.sidebar.file_uploader(
    "Upload student_scores.csv",
    type=["csv"]
)

if uploaded_file is None:
    st.info("👈 Please upload your student_scores.csv file from the sidebar.")
    st.markdown("""
    ### Dashboard Features
    - Student performance overview
    - Study hours and attendance analysis
    - Linear Regression model
    - Random Forest model
    - Model evaluation: MAE, RMSE and R²
    - Interactive student score prediction
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Unable to read CSV file: {e}")
    st.stop()

# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------
missing_features = [col for col in FEATURES if col not in df.columns]

if missing_features:
    st.error("Your CSV is missing these required columns:")
    st.write(missing_features)
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# Convert required columns to numeric
for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

target_candidates = [
    "final_score",
    "final_exam_score",
    "final_exam_marks",
    "final_marks",
    "exam_score",
    "score"
]

available_targets = [
    col for col in df.columns
    if col not in FEATURES
    and pd.api.types.is_numeric_dtype(df[col])
    and df[col].notna().sum() > 0
]

if not available_targets:
    st.error("No numeric target column found in the CSV.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

default_target = next(
    (col for col in target_candidates if col in available_targets),
    available_targets[0]
)

target = st.sidebar.selectbox(
    "Select Final Score Column",
    available_targets,
    index=available_targets.index(default_target)
)

df[target] = pd.to_numeric(df[target], errors="coerce")

# Keep rows with target values
df = df.dropna(subset=[target]).copy()

if len(df) < 10:
    st.error("At least 10 valid student records are required to train the models.")
    st.stop()

# Remove rows where every feature is missing
df = df.dropna(subset=FEATURES, how="all")

if len(df) < 10:
    st.error("Not enough valid student records after cleaning.")
    st.stop()

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------
X = df[FEATURES]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ))
    ])
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    predictions[name] = pred

    results[name] = {
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mean_squared_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred)
    }

best_model_name = min(results, key=lambda name: results[name]["MAE"])
best_model = models[best_model_name]
best_predictions = predictions[best_model_name]

st.sidebar.success("Models trained successfully!")

# --------------------------------------------------
# EXECUTIVE OVERVIEW
# --------------------------------------------------
if page == "Executive Overview":

    st.header("📊 Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", f"{len(df):,}")
    c2.metric("Average Score", f"{df[target].mean():.2f}")
    c3.metric("Highest Score", f"{df[target].max():.2f}")
    c4.metric("Lowest Score", f"{df[target].min():.2f}")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            df,
            x=target,
            nbins=20,
            title="Student Score Distribution",
            color_discrete_sequence=["#13C8C8"]
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.box(
            df,
            y=target,
            title="Student Score Range",
            color_discrete_sequence=["#9B72F2"]
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🏆 Model Summary")

    st.write("Best model based on lowest MAE:", best_model_name)

    st.dataframe(
        pd.DataFrame(results).T.round(3),
        use_container_width=True
    )

# --------------------------------------------------
# STUDENT DATA ANALYSIS
# --------------------------------------------------
elif page == "Student Data Analysis":

    st.header("📈 Student Data Analysis")

    left, right = st.columns(2)

    with left:
        fig = px.scatter(
            df,
            x="study_hours_per_week",
            y=target,
            title="Study Hours vs Final Score",
            color_discrete_sequence=["#18D4CE"],
            trendline="ols"
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.scatter(
            df,
            x="attendance_percentage",
            y=target,
            title="Attendance vs Final Score",
            color_discrete_sequence=["#A78BFA"],
            trendline="ols"
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Correlation")

    corr = df[FEATURES + [target]].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="Teal",
        title="Student Performance Correlation"
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
elif page == "Model Performance":

    st.header("🤖 Machine Learning Model Performance")

    st.write("Best Model:", best_model_name)

    comparison = pd.DataFrame(results).T.reset_index()
    comparison = comparison.rename(columns={"index": "Model"})

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Linear Regression",
        x=["MAE", "RMSE", "R²"],
        y=[
            results["Linear Regression"]["MAE"],
            results["Linear Regression"]["RMSE"],
            results["Linear Regression"]["R2"]
        ]
    ))

    fig.add_trace(go.Bar(
        name="Random Forest",
        x=["MAE", "RMSE", "R²"],
        y=[
            results["Random Forest"]["MAE"],
            results["Random Forest"]["RMSE"],
            results["Random Forest"]["R2"]
        ]
    ))

    fig.update_layout(
        title="Model Metrics Comparison",
        barmode="group",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Actual vs Predicted Scores")

    chart_df = pd.DataFrame({
        "Actual Score": y_test.values,
        "Predicted Score": best_predictions
    })

    fig = px.scatter(
        chart_df,
        x="Actual Score",
        y="Predicted Score",
        title=f"Actual vs Predicted - {best_model_name}",
        color_discrete_sequence=["#22D3EE"]
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction Error Analysis")

    error_df = pd.DataFrame({
        "Actual Score": y_test.values,
        "Predicted Score": best_predictions,
        "Error": y_test.values - best_predictions
    })

    fig = px.histogram(
        error_df,
        x="Error",
        nbins=20,
        title="Prediction Error Distribution",
        color_discrete_sequence=["#A78BFA"]
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "⬇️ Download Model Predictions",
        error_df.to_csv(index=False).encode("utf-8"),
        file_name="student_predictions.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# PREDICT STUDENT SCORE
# --------------------------------------------------
elif page == "Predict Student Score":

    st.header("🎯 Predict Student Final Score")

    st.write("Enter the student's academic details below.")

    with st.form("student_prediction_form"):

        c1, c2 = st.columns(2)

        with c1:
            study = st.number_input(
                "Study Hours Per Week",
                min_value=0.0,
                max_value=168.0,
                value=14.0
            )

            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=92.0
            )

            previous = st.number_input(
                "Previous Exam Score",
                min_value=0.0,
                max_value=100.0,
                value=78.0
            )

        with c2:
            assignments = st.number_input(
                "Assignments Completed",
                min_value=0.0,
                max_value=100.0,
                value=9.0
            )

            sleep = st.number_input(
                "Sleep Hours",
                min_value=0.0,
                max_value=24.0,
                value=7.0
            )

            selected_model = st.selectbox(
                "Select Prediction Model",
                list(models.keys()),
                index=list(models.keys()).index(best_model_name)
            )

        submitted = st.form_submit_button("🚀 Predict Final Score")

    if submitted:

        student = pd.DataFrame([{
            "study_hours_per_week": study,
            "attendance_percentage": attendance,
            "previous_exam_score": previous,
            "assignments_completed": assignments,
            "sleep_hours": sleep
        }], columns=FEATURES)

        score = models[selected_model].predict(student)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        st.metric("Predicted Final Score", f"{score:.2f}")

        if score >= 75:
            st.success("Excellent predicted performance!")
        elif score >= 50:
            st.info("Good predicted performance. Keep improving!")
        else:
            st.warning("More study and practice may help improve performance.")

# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------
elif page == "Dataset Explorer":

    st.header("🗂️ Dataset Explorer")

    st.write("Dataset Shape:", df.shape)

    st.subheader("Dataset Preview")

    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe().T.round(2),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Clean Dataset",
        df.to_csv(index=False).encode("utf-8"),
        file_name="student_scores_cleaned.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption("Student Score Analytics Dashboard | Python • Pandas • Scikit-learn • Streamlit")
