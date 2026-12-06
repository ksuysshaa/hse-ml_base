"""Streamlit app for the HW1 base car price model."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

TARGET = "selling_price"
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORICAL = ["fuel", "seller_type", "transmission", "owner", "seats"]
RAW_FEATURES = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]


def clean_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook's unit conversion to a raw car table."""
    missing = sorted(set(RAW_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    result = frame.copy()
    for column in ("mileage", "engine", "max_power"):
        result[column] = pd.to_numeric(
            result[column].astype("string").str.extract(r"([-+]?\d*\.?\d+)", expand=False),
            errors="coerce",
        )
    for column in ("year", "km_driven", "seats"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.drop(columns=["torque"])


def predict_raw(frame: pd.DataFrame, artifact: dict) -> pd.Series:
    """Predict prices directly from the original CSV schema."""
    clean = clean_features(frame)
    predictions = artifact["pipeline"].predict(clean[artifact["features"]])
    return pd.Series(predictions, index=frame.index, name="predicted_price")


def load_artifact(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)

HERE = Path(__file__).resolve().parent
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


@st.cache_resource
def model_artifact():
    return load_artifact(HERE / "car_price_model.pickle")


@st.cache_data
def training_data():
    return pd.read_csv(TRAIN_URL)


st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
st.title("Прогноз цены автомобиля")
st.caption("HW1 base · линейная Ridge-регрессия · цены в единицах исходного датасета")

artifact = model_artifact()
data = training_data()
eda, inference, weights = st.tabs(["Данные", "Прогноз", "Коэффициенты"])

with eda:
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=data, x="selling_price", bins=50, ax=ax)
        ax.set_title("Распределение цен")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=data, x="year", y="selling_price", alpha=0.15, s=15, ax=ax)
        ax.set_title("Цена и год выпуска")
        st.pyplot(fig)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=data, x="transmission", y="selling_price", showfliers=False, ax=ax)
    ax.set_title("Цена по типу коробки передач")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Исходные данные содержат дорогие выбросы; на boxplot они скрыты только для удобства чтения.")

with inference:
    st.write("Загрузите CSV с исходными признаками. Столбец `selling_price` необязателен и не используется при прогнозе.")
    sample = data[RAW_FEATURES].head(3).to_csv(index=False).encode("utf-8")
    st.download_button("Скачать образец CSV", sample, file_name="cars_example.csv", mime="text/csv")
    uploaded = st.file_uploader("CSV с автомобилями", type="csv")
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
            if incoming.empty:
                st.error("В файле нет строк для прогноза.")
            else:
                output = incoming.copy()
                output["predicted_price"] = predict_raw(incoming, artifact)
                st.dataframe(output, use_container_width=True)
                st.download_button("Скачать прогноз", output.to_csv(index=False).encode("utf-8"),
                                   file_name="car_price_predictions.csv", mime="text/csv")
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            st.error(f"Не удалось обработать CSV: {exc}")

with weights:
    pipeline = artifact["pipeline"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coef = pd.Series(pipeline.named_steps["model"].coef_, index=names, name="coefficient")
    selected = coef.reindex(coef.abs().sort_values(ascending=False).head(20).index).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#b84343" if value < 0 else "#287c71" for value in selected]
    ax.barh(selected.index, selected.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент модели")
    ax.set_title("20 наибольших по модулю коэффициентов")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Числовые признаки стандартизованы. Веса dummy-признаков отражают отличие от базовой категории; взаимосвязи признаков ограничивают причинную интерпретацию.")
