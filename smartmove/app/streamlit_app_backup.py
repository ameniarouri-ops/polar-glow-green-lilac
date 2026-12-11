import joblib
import pandas as pd
import streamlit as st

from src.config import ACTIVITY_LABELS, DATA_DIR, MODELS_DIR
from src.data_loader import load_feature_names


MODEL_PATH = MODELS_DIR / "best_model.joblib"
FEATURE_NAMES = load_feature_names()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_examples():
    names = load_feature_names()
    features = pd.read_csv(
        DATA_DIR / "train" / "X_train.txt",
        sep=r"\s+",
        header=None,
        names=names,
        nrows=5,
    )
    labels = pd.read_csv(
        DATA_DIR / "train" / "y_train.txt",
        header=None,
        nrows=5,
    ).iloc[:, 0]
    return features, labels


def validate_observation(observation):
    if observation.empty:
        raise ValueError("The uploaded CSV has no rows.")
    if len(observation.columns) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected 561 feature columns; found {len(observation.columns)}."
        )
    if list(observation.columns) != FEATURE_NAMES:
        mismatch = next(
            index
            for index, (actual, expected) in enumerate(
                zip(observation.columns, FEATURE_NAMES)
            )
            if actual != expected
        )
        raise ValueError(
            "Feature names or order do not match. "
            f"Column {mismatch + 1} must be {FEATURE_NAMES[mismatch]!r}, "
            f"not {observation.columns[mismatch]!r}."
        )
    try:
        observation = observation.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Every feature value must be numeric: {error}") from error
    if observation.isna().any().any():
        raise ValueError("Input contains missing feature values.")
    return observation


def main():
    st.set_page_config(page_title="SmartMove activity recognition")
    st.title("SmartMove: Human Activity Recognition")
    st.write("Predict one of the six activities from the 561 UCI HAR features.")

    if not MODEL_PATH.is_file():
        st.error("Model not found. Run `python -m src.train` from the project root first.")
        st.stop()
    model = load_model()

    input_type = st.radio(
        "Choose an input",
        ("Pre-recorded observation", "Upload a CSV"),
    )
    if input_type == "Pre-recorded observation":
        examples, labels = load_examples()
        selected = st.selectbox(
            "Training-set example",
            range(len(examples)),
            format_func=lambda index: (
                f"Observation {index + 1} ({ACTIVITY_LABELS[int(labels.iloc[index])]})"
            ),
        )
        observation = examples.iloc[[selected]]
    else:
        uploaded_file = st.file_uploader(
            "Upload a CSV with the exact 561 feature names in the correct order",
            type="csv",
        )
        if uploaded_file is None:
            st.info("Choose a CSV file to continue.")
            return
        observation = pd.read_csv(uploaded_file)
    try:
        observation = validate_observation(observation)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    predictions = model.predict(observation[FEATURE_NAMES])
    output = pd.DataFrame({
        "row": range(1, len(predictions) + 1),
        "predicted_activity": [
            ACTIVITY_LABELS[int(label)] for label in predictions
        ],
    })
    st.subheader("Predicted activity")
    st.dataframe(output, hide_index=True)


if __name__ == "__main__":
    main()
