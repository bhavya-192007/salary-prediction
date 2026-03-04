import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fair Salary Predictor", page_icon="💼", layout="wide")

# ── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f0f9ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #6b7280;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #1d4ed8;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #374151;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── FEATURE ENGINEERING ──────────────────────────────────────────────────────
def preprocess_features(data):
    data = data.copy()
    data["Is_Fresher"] = (data["Current_CTC"] == 0).astype(int)
    data["Exp_Ratio"] = data["Total_Experience_in_field_applied"] / (
        data["Total_Experience"] + 1
    )
    edu_cols = ["Graduation_Specialization", "PG_Specialization", "PHD_Specialization"]
    for col in edu_cols:
        if col in data.columns:
            data[col] = data[col].fillna("None")
    data = data.drop(columns=["IDX", "Applicant_ID"], errors="ignore")
    return data


# ── MODEL TRAINING (CACHED) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_model(df_raw):
    df = preprocess_features(df_raw.copy())

    target = "Expected_CTC"
    X = df.drop(columns=[target])
    y = df[target]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
                ),
            ),
        ]
    )
    model_pipeline.fit(X_train, y_train)

    test_preds = model_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, test_preds)
    rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    r2 = r2_score(y_test, test_preds)

    cv_scores = cross_val_score(model_pipeline, X, y, cv=5, scoring="r2")

    # Feature importance
    ohe_feature_names = (
        model_pipeline.named_steps["preprocessor"]
        .transformers_[1][1]
        .named_steps["onehot"]
        .get_feature_names_out(categorical_cols)
    )
    all_feature_names = numerical_cols + list(ohe_feature_names)
    importances = model_pipeline.named_steps["regressor"].feature_importances_
    feature_importance_df = pd.DataFrame(
        {"Feature": all_feature_names, "Importance": importances}
    ).sort_values(by="Importance", ascending=False)

    results_df = pd.DataFrame(
        {
            "Actual_CTC": y_test.values,
            "Predicted_Fair_CTC": test_preds,
            "Range_Lower": test_preds - mae,
            "Range_Upper": test_preds + mae,
        }
    )

    return {
        "model": model_pipeline,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "cv_scores": cv_scores,
        "feature_importance": feature_importance_df,
        "results_df": results_df,
        "X_test": X_test,
        "y_test": y_test,
        "test_preds": test_preds,
        "df": df,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
    }


# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="main-header">💼 Automated Fair Salary Prediction System</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Upload your HR dataset, train the model, and generate bias-free salary recommendations.</div>',
    unsafe_allow_html=True,
)

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/salary.png", width=80)
    st.markdown("### ⚙️ Configuration")
    uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])
    st.markdown("---")
    st.markdown("**Model:** Gradient Boosting Regressor")
    st.markdown("**Estimators:** 100")
    st.markdown("**Max Depth:** 5")
    st.markdown("**Learning Rate:** 0.1")
    st.markdown("---")
    st.markdown("**Built by:** K. Bhavya Sri")
    st.markdown("**Domain:** Machine Learning / HR Tech")

# ── MAIN CONTENT ─────────────────────────────────────────────────────────────
if uploaded_file is None:
    st.info(
        "👈 Please upload your `expected_ctc.csv` file from the sidebar to get started."
    )
    st.markdown("#### What this app does:")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("🔍 **Explore** your HR data with interactive charts")
    with col2:
        st.markdown("🤖 **Train** a Gradient Boosting model with one click")
    with col3:
        st.markdown("📊 **Generate** fair salary ranges for every candidate")
    st.stop()

# Load data
df_raw = pd.read_csv(uploaded_file)

# Train model
with st.spinner("🔄 Training model — this may take a moment..."):
    results = train_model(df_raw)

model = results["model"]
mae = results["mae"]
rmse = results["rmse"]
r2 = results["r2"]
cv_scores = results["cv_scores"]
feature_imp_df = results["feature_importance"]
results_df = results["results_df"]
df = results["df"]
categorical_cols = results["categorical_cols"]
numerical_cols = results["numerical_cols"]
test_preds = results["test_preds"]
y_test = results["y_test"]
X_test = results["X_test"]

# ── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Data Overview",
        "📈 EDA",
        "🤖 Model Performance",
        "🔮 Predict Salary",
        "📥 HR Recommendations",
    ]
)


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        '<div class="section-title">Dataset Summary</div>', unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df_raw):,}</div></div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Total Features</div>
            <div class="metric-value">{df_raw.shape[1]}</div></div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Missing Values</div>
            <div class="metric-value">{df_raw.isnull().sum().sum():,}</div></div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Avg Expected CTC</div>
            <div class="metric-value">₹{df_raw['Expected_CTC'].mean():,.0f}</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("#### 🔎 Raw Data Preview")
    st.dataframe(df_raw.head(20), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### 📋 Column Info")
        info_df = pd.DataFrame(
            {
                "Column": df_raw.columns,
                "Type": df_raw.dtypes.values,
                "Missing": df_raw.isnull().sum().values,
                "Missing %": (df_raw.isnull().sum().values / len(df_raw) * 100).round(
                    2
                ),
            }
        )
        st.dataframe(info_df, use_container_width=True)
    with col_right:
        st.markdown("#### 📐 Descriptive Statistics")
        st.dataframe(df_raw.describe().T.round(2), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        '<div class="section-title">Exploratory Data Analysis</div>',
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("##### Distribution of Expected CTC")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df_raw["Expected_CTC"], kde=True, color="steelblue", ax=ax)
        ax.set_title("Distribution of Expected CTC")
        ax.set_xlabel("Expected CTC (₹)")
        st.pyplot(fig)
        plt.close()

    with col_r:
        st.markdown("##### Correlation Heatmap")
        numeric_df = df_raw.select_dtypes(include=np.number)
        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, annot_kws={"size": 7}
        )
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)
        plt.close()

    st.markdown("##### Total Experience vs Expected CTC")
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.boxplot(
        x=df_raw["Total_Experience"], y=df_raw["Expected_CTC"], ax=ax, color="lightblue"
    )
    ax.set_title("Total Experience vs Expected CTC")
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown(
        '<div class="section-title">Model Performance</div>', unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">R² Score</div>
            <div class="metric-value">{r2:.4f}</div></div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">MAE</div>
            <div class="metric-value">₹{mae:,.0f}</div></div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">RMSE</div>
            <div class="metric-value">₹{rmse:,.0f}</div></div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">CV Mean R²</div>
            <div class="metric-value">{cv_scores.mean():.4f}</div></div>""",
            unsafe_allow_html=True,
        )

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("##### Top 10 Feature Importances")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            x="Importance",
            y="Feature",
            data=feature_imp_df.head(10),
            palette="Blues_r",
            ax=ax,
        )
        ax.set_title("Top 10 Salary Drivers")
        st.pyplot(fig)
        plt.close()

    with col_r:
        st.markdown("##### Residual Plot")
        residuals = y_test.values - test_preds
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(x=test_preds, y=residuals, alpha=0.5, color="steelblue", ax=ax)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title("Residuals vs Predicted CTC")
        ax.set_xlabel("Predicted CTC")
        ax.set_ylabel("Residual (Error)")
        st.pyplot(fig)
        plt.close()

    st.markdown("##### 5-Fold Cross-Validation Scores")
    cv_df = pd.DataFrame(
        {
            "Fold": [f"Fold {i+1}" for i in range(len(cv_scores))],
            "R² Score": cv_scores.round(4),
        }
    )
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.barplot(x="Fold", y="R² Score", data=cv_df, palette="Set2", ax=ax)
    ax.set_ylim(cv_scores.min() - 0.01, 1.0)
    ax.set_title(
        f"CV R² Scores — Mean: {cv_scores.mean():.4f}, Std: {cv_scores.std():.4f}"
    )
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — PREDICT SALARY (SINGLE CANDIDATE)
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown(
        '<div class="section-title">🔮 Predict Fair Salary for a New Candidate</div>',
        unsafe_allow_html=True,
    )
    st.markdown("Fill in the candidate's details below and click **Predict**.")

    # Infer unique values for dropdowns from training data
    def get_unique(col):
        if col in df.columns:
            return sorted(df[col].dropna().unique().tolist())
        return []

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Experience & CTC**")
            total_exp = st.number_input(
                "Total Experience (yrs)", min_value=0, max_value=40, value=3
            )
            field_exp = st.number_input(
                "Experience in Applied Field (yrs)", min_value=0, max_value=40, value=2
            )
            current_ctc = st.number_input("Current CTC (₹)", min_value=0, value=0)

        with col2:
            st.markdown("**Role & Department**")
            designation = st.selectbox(
                "Designation",
                get_unique("Designation") or ["Engineer", "Manager", "Analyst"],
            )
            department = st.selectbox(
                "Department", get_unique("Department") or ["IT", "HR", "Finance"]
            )
            role = st.selectbox(
                "Role", get_unique("Role") or ["Junior", "Senior", "Lead"]
            )

        with col3:
            st.markdown("**Education**")
            grad_spec = st.selectbox(
                "Graduation Specialization",
                get_unique("Graduation_Specialization") or ["Computer Science", "None"],
            )
            pg_spec = st.selectbox(
                "PG Specialization", ["None"] + get_unique("PG_Specialization")
            )
            phd_spec = st.selectbox(
                "PhD Specialization", ["None"] + get_unique("PHD_Specialization")
            )

        submitted = st.form_submit_button(
            "🔮 Predict Fair Salary", use_container_width=True
        )

    if submitted:
        input_dict = {
            "Total_Experience": total_exp,
            "Total_Experience_in_field_applied": field_exp,
            "Current_CTC": current_ctc,
            "Designation": designation,
            "Department": department,
            "Role": role,
            "Graduation_Specialization": grad_spec,
            "PG_Specialization": pg_spec,
            "PHD_Specialization": phd_spec,
        }

        # Add any remaining numerical columns as 0
        for col in numerical_cols:
            if col not in input_dict:
                input_dict[col] = 0
        for col in categorical_cols:
            if col not in input_dict:
                input_dict[col] = "Missing"

        input_df = pd.DataFrame([input_dict])
        input_df["Is_Fresher"] = (input_df["Current_CTC"] == 0).astype(int)
        input_df["Exp_Ratio"] = input_df["Total_Experience_in_field_applied"] / (
            input_df["Total_Experience"] + 1
        )

        predicted_ctc = model.predict(input_df)[0]
        lower = predicted_ctc - mae
        upper = predicted_ctc + mae

        st.success("✅ Prediction Complete!")
        r1, r2_col, r3 = st.columns(3)
        with r1:
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Predicted Fair CTC</div>
                <div class="metric-value">₹{predicted_ctc:,.0f}</div></div>""",
                unsafe_allow_html=True,
            )
        with r2_col:
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Range Lower (−MAE)</div>
                <div class="metric-value">₹{max(0, lower):,.0f}</div></div>""",
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f"""<div class="metric-card">
                <div class="metric-label">Range Upper (+MAE)</div>
                <div class="metric-value">₹{upper:,.0f}</div></div>""",
                unsafe_allow_html=True,
            )

        st.info(
            f"💡 Recommended negotiation window: **₹{max(0,lower):,.0f}** → **₹{upper:,.0f}**"
        )


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — HR RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown(
        '<div class="section-title">HR Decision Support — Full Test Set Recommendations</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"Model tolerance (MAE): **₹{mae:,.0f}** | Total candidates: **{len(results_df):,}**"
    )

    # Filters
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        min_pred = st.number_input("Min Predicted CTC Filter (₹)", value=0, step=10000)
    with col_f2:
        max_pred = st.number_input(
            "Max Predicted CTC Filter (₹)",
            value=int(results_df["Predicted_Fair_CTC"].max()),
            step=10000,
        )

    filtered_df = results_df[
        (results_df["Predicted_Fair_CTC"] >= min_pred)
        & (results_df["Predicted_Fair_CTC"] <= max_pred)
    ].copy()

    # Format
    for col in ["Actual_CTC", "Predicted_Fair_CTC", "Range_Lower", "Range_Upper"]:
        filtered_df[col] = filtered_df[col].apply(lambda x: f"₹{x:,.0f}")

    st.dataframe(filtered_df, use_container_width=True)

    # Download
    csv_data = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download HR_Salary_Recommendations.csv",
        data=csv_data,
        file_name="HR_Salary_Recommendations.csv",
        mime="text/csv",
        use_container_width=True,
    )
