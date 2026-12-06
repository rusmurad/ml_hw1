from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from inference import load_artifact, predict, preprocess


DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
DATA_PATH = Path(__file__).with_name("data") / "cars_train.csv"


@st.cache_resource
def get_artifact():
    return load_artifact()


@st.cache_data(show_spinner=False)
def load_training_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    with urlopen(DATA_URL, timeout=15) as response:
        return pd.read_csv(BytesIO(response.read()))


def validate_input(frame, artifact):
    missing = [column for column in artifact["input_columns"] if column not in frame]
    if missing:
        raise ValueError("Не найдены обязательные столбцы: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Файл не содержит строк с автомобилями.")

    for column in ("year", "km_driven"):
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & values.isna()
        if invalid.any():
            raise ValueError(f"В столбце «{column}» есть нечисловые значения.")
        if np.isinf(values.dropna()).any():
            raise ValueError(f"В столбце «{column}» есть бесконечные значения.")


def show_prediction(artifact):
    st.subheader("Прогноз по CSV-файлу")
    uploaded = st.file_uploader("Загрузите CSV с признаками автомобилей", type="csv")
    st.caption("Обязательные столбцы: " + ", ".join(artifact["input_columns"]))
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
            validate_input(frame, artifact)
            predictions = predict(frame, artifact)
            result = pd.DataFrame({"Строка": np.arange(1, len(frame) + 1), "Прогноз цены": predictions})
            st.dataframe(result, width="stretch", hide_index=True)
            st.caption("Строки результата соответствуют порядку строк в исходном CSV.")
            st.download_button(
                "Скачать прогнозы CSV", result.to_csv(index=False),
                file_name="car_price_predictions.csv", mime="text/csv", on_click="ignore",
            )
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Не удалось обработать CSV: {exc}")


def show_eda():
    st.subheader("Исследовательский анализ обучающих данных")
    try:
        data = load_training_data()
    except (OSError, ValueError):
        st.warning("Не удалось прочитать обучающие данные. Проверьте доступ к GitHub или файл data/cars_train.csv.")
        return
    if "selling_price" not in data:
        st.warning("В обучающем CSV отсутствует столбец selling_price.")
        return
    try:
        artifact = get_artifact()
        missing = [column for column in artifact["input_columns"] if column not in data]
        if missing:
            st.warning("Для EDA не хватает столбцов: " + ", ".join(missing))
            return
    except (FileNotFoundError, KeyError, TypeError):
        st.warning("Не удалось загрузить модель для подготовки данных EDA.")
        return
    if "name" in data:
        data = data.drop_duplicates(subset=[column for column in data if column != "selling_price"])
    left, right = st.columns(2)
    for container, column, title in (
        (left, "fuel", "Цена по типу топлива"),
        (right, "transmission", "Цена по коробке передач"),
    ):
        if column in data:
            with container:
                fig, ax = plt.subplots()
                data.boxplot(column="selling_price", by=column, ax=ax, grid=False)
                ax.set_title(title)
                ax.set_xlabel("")
                ax.set_ylabel("Цена")
                fig.suptitle("")
                st.pyplot(fig)
                plt.close(fig)
    numeric_columns = ["year", "selling_price", "km_driven", "mileage", "engine", "max_power", "seats"]
    try:
        prepared = preprocess(data, artifact)
        numeric = prepared[[column for column in numeric_columns if column not in ("selling_price", "seats")]].copy()
        numeric["seats"] = pd.to_numeric(data["seats"], errors="coerce").fillna(artifact["medians"]["seats"]).astype(int)
        numeric["selling_price"] = pd.to_numeric(data["selling_price"], errors="coerce")
        numeric = numeric.reindex(columns=numeric_columns).dropna()
    except (KeyError, TypeError, ValueError):
        st.warning("Не удалось подготовить числовые признаки обучающих данных для EDA.")
        return
    if numeric.empty:
        st.warning("В обучающих данных нет полных числовых строк для EDA.")
        return
    st.subheader("Корреляция Пирсона числовых признаков")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric.corr(method="pearson"), annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Попарные зависимости числовых признаков")
    pair = sns.pairplot(numeric, corner=True, height=1.7, plot_kws={"s": 8, "alpha": 0.5})
    st.pyplot(pair.figure)
    plt.close(pair.figure)


def show_model(artifact):
    st.subheader("Модель Ridge")
    st.write("Модель обучена на числовых признаках и One-Hot-кодированных категориях.")
    metrics = st.columns(3)
    metrics[0].metric("R² на тесте", "0.6452")
    metrics[1].metric("MSE на тесте", "203 961 400 000")
    metrics[2].metric("Прогноз в пределах ±10%", "24,7%")
    st.caption("Тестовые значения из ноутбука: R² = 0.6451786, MSE = 2.039614 × 10¹¹; доля прогнозов с ошибкой до 10% = 0.247.")
    st.warning("Коэффициенты показаны со знаком. Их абсолютные значения нельзя сравнивать как важность признаков: признаки не масштабировались.")
    coefficients = pd.DataFrame({"Признак": artifact["feature_names"], "Коэффициент": artifact["model"].coef_}).set_index("Признак")
    st.bar_chart(coefficients, horizontal=True)
    st.dataframe(coefficients, width="stretch")


st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")
st.title("Оценка стоимости автомобиля")
prediction_tab, eda_tab, model_tab = st.tabs(
    ["Прогнозирование", "EDA", "Информация о модели"], on_change="rerun"
)
if prediction_tab.open or model_tab.open:
    try:
        artifact = get_artifact()
    except FileNotFoundError:
        st.error("Положите сохранённый model.pickle рядом с app.py.")
        st.stop()
with prediction_tab:
    if prediction_tab.open:
        show_prediction(artifact)
with eda_tab:
    if eda_tab.open:
        show_eda()
with model_tab:
    if model_tab.open:
        show_model(artifact)
