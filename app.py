import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Food Waste Prediction & Reduction",
    layout="wide"
)

st.title("🍽️ Food Waste Prediction & Reduction Dashboard")
st.write()
"""
    This one-page web application lets you explore your food waste dataset,
    filter it interactively, visualize patterns, and compare prediction models.
    """

st.sidebar.header("1. Load Dataset")

default_path = "global_food_wastage_dataset.csv"

use_default = st.sidebar.checkbox("Use default dataset path", value=True)

if use_default:
    try:
        df = pd.read_csv(default_path)
        st.sidebar.success(f"Loaded dataset from: {default_path}")
    except Exception as e:
        st.sidebar.error(f"Could not load default dataset: {e}")
        df = None
else:
    uploaded = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.sidebar.success("Uploaded dataset successfully.")
    else:
        df = None

if df is None:
    st.warning("Please load a dataset to continue.")
    st.stop()

st.subheader("📊 Dataset Overview")

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("**Shape**")
    st.write(f"{df.shape[0]} rows × {df.shape[1]} columns")

    st.markdown("**Column Names**")
    st.write(list(df.columns))

    st.markdown("**Summary (numeric columns)**")
    st.dataframe(df.describe())

with col2:
    st.markdown("**First 10 rows**")
    st.dataframe(df.head(10))

st.subheader("🧩 Select Columns for Analysis")

object_cols = [c for c in df.columns if df[c].dtype == "object"]
numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

if not object_cols or not numeric_cols:
    st.error("Dataset must have at least one text (object) column and one numeric column.")
    st.stop()

country_col = st.selectbox(
    "Select column for Country / Region",
    options=object_cols
)

category_col = st.selectbox(
    "Select column for Food Category (or similar)",
    options=object_cols
)

year_col = st.selectbox(
    "Select column for Year",
    options=df.columns
)

waste_col = st.selectbox(
    "Select NUMERIC column for Food Waste Amount",
    options=numeric_cols
)

try:
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
except Exception:
    pass

df_filtered_base = df[[country_col, category_col, year_col, waste_col]].dropna()

if df_filtered_base.empty:
    st.error("After dropping missing values, there are no rows left. Please check your column choices.")
    st.stop()

st.subheader("🎯 Interactive Filters")

st.sidebar.header("2. Filter Data")

countries = st.sidebar.multiselect(
    "Filter by Country / Region",
    options=sorted(df_filtered_base[country_col].dropna().unique())
)

categories = st.sidebar.multiselect(
    "Filter by Food Category",
    options=sorted(df_filtered_base[category_col].dropna().unique())
)

years = st.sidebar.multiselect(
    "Filter by Year",
    options=sorted(df_filtered_base[year_col].dropna().unique())
)

filtered_df = df_filtered_base.copy()

if countries:
    filtered_df = filtered_df[filtered_df[country_col].isin(countries)]

if categories:
    filtered_df = filtered_df[filtered_df[category_col].isin(categories)]

if years:
    filtered_df = filtered_df[filtered_df[year_col].isin(years)]

st.markdown(f"**Filtered rows:** {filtered_df.shape[0]}")

if filtered_df.empty:
    st.warning("No data left after applying filters. Try removing some filters.")
    st.stop()

st.subheader("📈 Visual Exploration")

tab1, tab2 = st.tabs(["Total by Country", "Trend Over Time"])

with tab1:
    st.markdown("**Total Food Waste by Country / Region**")
    agg_country = filtered_df.groupby(country_col)[waste_col].sum().sort_values(ascending=False).head(20)
    fig, ax = plt.subplots()
    agg_country.plot(kind="bar", ax=ax)
    ax.set_ylabel("Total Food Waste")
    ax.set_xlabel("Country / Region")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    st.pyplot(fig)

with tab2:
    st.markdown("**Food Waste Over Time**")
    agg_year = filtered_df.groupby(year_col)[waste_col].sum().sort_index()
    fig2, ax2 = plt.subplots()
    agg_year.plot(kind="line", marker="o", ax=ax2)
    ax2.set_ylabel("Total Food Waste")
    ax2.set_xlabel("Year")
    st.pyplot(fig2)

st.subheader("🤖 Model Comparison: Predict High vs Low Food Waste")

st.markdown(
    """
    We create a binary label **High_Waste_Flag** using the median of the selected
    waste column as a threshold.  
    Values >= median → High Waste (1), values < median → Low Waste (0).
    """
)

median_waste = df_filtered_base[waste_col].median()
df_model = df_filtered_base.copy()
df_model["High_Waste_Flag"] = (df_model[waste_col] >= median_waste).astype(int)

st.markdown(f"**Median of `{waste_col}` used as threshold:** {median_waste:.3f}")

available_features = [c for c in df_model.columns if pd.api.types.is_numeric_dtype(df_model[c])]

if "High_Waste_Flag" in available_features:
    available_features.remove("High_Waste_Flag")

st.markdown("**Select Features for the Model (numeric columns only)**")
chosen_features = st.multiselect(
    "Choose input features:",
    options=available_features,
    default=[col for col in available_features if col in [year_col, waste_col]] or available_features[:1]
)

if not chosen_features:
    st.warning("Please select at least one feature to train the model.")
    st.stop()

X = df_model[chosen_features].copy()
y = df_model["High_Waste_Flag"]

test_size = st.slider(
    "Test size (fraction of data for testing)",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_choice = st.selectbox(
    "Select model",
    ["Logistic Regression", "Random Forest"]
)

if st.button("Train & Evaluate Model"):
    if model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.markdown(f"### ✅ Accuracy: {acc:.3f}")

    st.markdown("**Classification Report**")
    st.text(classification_report(y_test, y_pred, target_names=["Low Waste", "High Waste"]))

    st.markdown("**Confusion Matrix**")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots()
    im = ax_cm.imshow(cm, interpolation="nearest")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred Low", "Pred High"])
    ax_cm.set_yticklabels(["True Low", "True High"])
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")

    for (i, j), val in pd.DataFrame(cm).stack().items():
        ax_cm.text(j, i, int(val), ha="center", va="center")

    st.pyplot(fig_cm)

    st.info(
        "Interpretation: Large values on the diagonal mean correct predictions; "
        "large values off the diagonal mean misclassifications."
    )

st.success("Tip: Change filters, features, and model type to explore different scenarios.")

