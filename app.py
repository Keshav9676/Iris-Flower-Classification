import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide",
)

st.title("🌸 Iris Flower Classification")
st.write(
    "An interactive machine learning application that compares "
    "Logistic Regression, Gaussian Naive Bayes, and K-Nearest Neighbors."
)

# -------------------------------------------------
# Load and prepare the dataset
# Keep Iris.csv in the same folder as app.py.
# -------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("Iris.csv")

    required_columns = [
        "Id",
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm",
        "Species",
    ]

    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing these required columns: "
            + ", ".join(missing_columns)
        )

    data = data.dropna(subset=required_columns).copy()

    encoder = LabelEncoder()
    data["SpeciesEncoded"] = encoder.fit_transform(data["Species"])

    return data, encoder


try:
    df, label_encoder = load_data()
except Exception as error:
    st.error(f"Could not load Iris.csv: {error}")
    st.info("Make sure Iris.csv is present in the same folder as app.py.")
    st.stop()

feature_columns = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]

X = df[feature_columns]
y = df["SpeciesEncoded"]

# -------------------------------------------------
# Train-test split
# The original notebook uses a 50:50 split.
# random_state=42 keeps the split reproducible.
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
)

# -------------------------------------------------
# Train models using the same approach as notebook
# -------------------------------------------------
@st.cache_resource
def train_models(X_train, y_train):
    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(X_train, y_train)

    naive_bayes_model = GaussianNB()
    naive_bayes_model.fit(X_train, y_train)

    knn_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]
    )

    param_grid = {
        "knn__n_neighbors": [3, 5, 7, 9]
    }

    knn_model = GridSearchCV(
        estimator=knn_pipeline,
        param_grid=param_grid,
        cv=5,
    )
    knn_model.fit(X_train, y_train)

    return logistic_model, naive_bayes_model, knn_model


logistic_model, naive_bayes_model, knn_model = train_models(
    X_train, y_train
)

models = {
    "Logistic Regression": logistic_model,
    "Gaussian Naive Bayes": naive_bayes_model,
    "K-Nearest Neighbors": knn_model,
}

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section",
    ["Project Overview", "Model Evaluation", "Make a Prediction", "Dataset"],
)

st.sidebar.markdown("---")
st.sidebar.write("**Training configuration**")
st.sidebar.write(f"Total records: {len(df)}")
st.sidebar.write(f"Training records: {len(X_train)} (50%)")
st.sidebar.write(f"Testing records: {len(X_test)} (50%)")
st.sidebar.write("Random state: 42")

# -------------------------------------------------
# Project overview
# -------------------------------------------------
if page == "Project Overview":
    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Training Records", len(X_train))
    col3.metric("Testing Records", len(X_test))

    st.markdown("### Dataset distribution")
    species_counts = df["Species"].value_counts().rename_axis("Species").reset_index(name="Count")
    st.bar_chart(species_counts, x="Species", y="Count")

    st.markdown("### Machine learning models")
    st.write(
        "- **Logistic Regression:** A classification algorithm used to predict "
        "the flower species.\n"
        "- **Gaussian Naive Bayes:** A probabilistic classifier based on Bayes' theorem.\n"
        "- **K-Nearest Neighbors:** Classifies a flower using nearby training samples. "
        "Features are standardized and the number of neighbors is selected using "
        "GridSearchCV."
    )

    st.info(
        "As specified in the project instructions, the models are trained on "
        "50% of the dataset and evaluated on the remaining 50%."
    )

# -------------------------------------------------
# Model evaluation
# -------------------------------------------------
elif page == "Model Evaluation":
    st.subheader("Model Performance Comparison")

    results = []
    predictions = {}

    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by="Accuracy", ascending=False
    )

    metric_columns = st.columns(3)
    for column, row in zip(metric_columns, results):
        column.metric(
            label=row["Model"],
            value=f"{row['Accuracy'] * 100:.2f}%",
        )

    st.markdown("### Accuracy comparison")
    st.bar_chart(results_df, x="Model", y="Accuracy")

    selected_model_name = st.selectbox(
        "Select a model to view detailed evaluation",
        list(models.keys()),
    )

    selected_predictions = predictions[selected_model_name]

    st.markdown(f"### {selected_model_name}")

    report = classification_report(
        y_test,
        selected_predictions,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

    st.markdown("### Confusion Matrix")
    cm = confusion_matrix(
        y_test,
        selected_predictions,
        labels=list(range(len(label_encoder.classes_))),
    )

    fig, ax = plt.subplots()
    image = ax.imshow(cm)
    ax.set_title(f"Confusion Matrix - {selected_model_name}")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")
    ax.set_xticks(range(len(label_encoder.classes_)))
    ax.set_yticks(range(len(label_encoder.classes_)))
    ax.set_xticklabels(label_encoder.classes_, rotation=25, ha="right")
    ax.set_yticklabels(label_encoder.classes_)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if selected_model_name == "K-Nearest Neighbors":
        st.write(
            "Best number of neighbors:",
            knn_model.best_params_["knn__n_neighbors"],
        )
        st.write(f"Best cross-validation score: {knn_model.best_score_:.3f}")

# -------------------------------------------------
# Single flower prediction
# -------------------------------------------------
elif page == "Make a Prediction":
    st.subheader("Predict Iris Flower Species")
    st.write("Enter the flower measurements below.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            sepal_length = st.number_input(
                "Sepal Length (cm)", min_value=0.0, max_value=10.0,
                value=5.1, step=0.1
            )
            sepal_width = st.number_input(
                "Sepal Width (cm)", min_value=0.0, max_value=10.0,
                value=3.5, step=0.1
            )

        with col2:
            petal_length = st.number_input(
                "Petal Length (cm)", min_value=0.0, max_value=10.0,
                value=1.4, step=0.1
            )
            petal_width = st.number_input(
                "Petal Width (cm)", min_value=0.0, max_value=10.0,
                value=0.2, step=0.1
            )

        selected_model_name = st.selectbox(
            "Choose prediction model",
            list(models.keys()),
        )

        submitted = st.form_submit_button("Predict Species")

    if submitted:
        input_data = pd.DataFrame(
            [
                [
                    sepal_length,
                    sepal_width,
                    petal_length,
                    petal_width,
                ]
            ],
            columns=feature_columns,
        )

        prediction = models[selected_model_name].predict(input_data)[0]
        predicted_species = label_encoder.inverse_transform([prediction])[0]

        st.success(f"Predicted Iris Species: **{predicted_species}**")

        if hasattr(models[selected_model_name], "predict_proba"):
            probabilities = models[selected_model_name].predict_proba(input_data)[0]
            probability_df = pd.DataFrame(
                {
                    "Species": label_encoder.classes_,
                    "Probability": probabilities,
                }
            ).sort_values("Probability", ascending=False)

            st.markdown("### Prediction probabilities")
            st.dataframe(probability_df, use_container_width=True)
            st.bar_chart(probability_df, x="Species", y="Probability")

# -------------------------------------------------
# Dataset
# -------------------------------------------------
elif page == "Dataset":
    st.subheader("Iris Dataset")
    st.write("Preview of the dataset used by the application.")

    st.dataframe(df.drop(columns=["SpeciesEncoded"]), use_container_width=True)

    st.markdown("### Dataset information")
    col1, col2 = st.columns(2)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", 6)

    st.markdown("### Species counts")
    st.dataframe(
        df["Species"].value_counts().rename("Count"),
        use_container_width=True,
    )

st.markdown("---")
st.caption("Iris Flower Classification | Built with Python, Scikit-learn and Streamlit")
