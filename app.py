import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Car price estimator", layout="wide")
st.title("Оценка стоимости автомобиля")
st.caption("Линейная Ridge-регрессия с feature engineering")

MODEL_PATH = Path(__file__).with_name("car_price_model.pkl")
if not MODEL_PATH.exists():
    st.error("Не найден car_price_model.pkl. Сначала выполните последнюю секцию ноутбука и положите pickle рядом с app.py.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]
raw_medians = bundle["raw_numeric_medians"]
engineered_medians = bundle["engineered_medians"]
category_modes = bundle["categorical_modes"]
reference_year = bundle["reference_year"]

def parse_rpm(value):
    if pd.isna(value):
        return np.nan
    nums = re.findall(r"\d+", str(value))
    if len(nums) == 2:
        return (int(nums[0]) + int(nums[1])) / 2
    if len(nums) == 1:
        return float(nums[0])
    return np.nan

def prepare_features(raw):
    x = raw.copy()

    # приводим числовые признаки из строкового формата
    for col in ["mileage", "engine", "max_power"]:
        if col in x:
            x[col] = pd.to_numeric(
                x[col].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
                errors="coerce"
            )

    if "torque" in x and not pd.api.types.is_numeric_dtype(x["torque"]):
        torque_raw = x["torque"].astype(str).str.lower()
        torque_value = pd.to_numeric(
            torque_raw.str.extract(r"(\d+(?:\.\d+)?)")[0],
            errors="coerce"
        )
        is_kgm = torque_raw.str.contains(r"kgm|kg\s*m", na=False)
        x["torque"] = torque_value.where(~is_kgm, torque_value * 9.80665)
        if "max_torque_rpm" not in x:
            rpm = torque_raw.str.extract(r"(?:at|@)\s*([\d\s-]+)\s*rpm")[0]
            x["max_torque_rpm"] = rpm.map(parse_rpm)

    for col, value in raw_medians.items():
        if col in x:
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(value)
        elif col != "selling_price":
            x[col] = value

    for col, value in category_modes.items():
        if col not in x:
            x[col] = value
        else:
            x[col] = x[col].fillna(value)

    x = x.drop(columns=["selling_price"], errors="ignore")
    x["car_age"] = (reference_year - x["year"]).clip(lower=0)
    x["km_per_year"] = x["km_driven"] / x["car_age"].clip(lower=1)
    engine_l = (x["engine"] / 1000).replace(0, np.nan)
    x["power_per_litre"] = x["max_power"] / engine_l
    x["torque_per_litre"] = x["torque"] / engine_l

    for col in ["km_driven", "max_power", "torque", "engine"]:
        x[f"log_{col}"] = np.log1p(pd.to_numeric(x[col], errors="coerce").clip(lower=0))

    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(engineered_medians)

    if "name" in x:
        x["name"] = x["name"].astype(str).str.strip().str.split().str[0]

    x = pd.get_dummies(x, drop_first=True, dtype=float)
    x = x.reindex(columns=feature_columns, fill_value=0)
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0)
    return x

tab_csv, tab_form, tab_eda = st.tabs(["Загрузка CSV", "Один автомобиль", "EDA и модель"])

with tab_csv:
    st.subheader("Прогноз для CSV")
    uploaded = st.file_uploader("Загрузите CSV с признаками автомобилей", type=["csv"])
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        st.write("Первые строки исходного файла", raw.head())
        try:
            prepared = prepare_features(raw)
            prediction = model.predict(scaler.transform(prepared))
            result = raw.copy()
            result["predicted_selling_price"] = prediction
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Скачать прогнозы",
                result.to_csv(index=False).encode("utf-8"),
                "car_price_predictions.csv",
                "text/csv"
            )
        except Exception as exc:
            st.error(f"Не удалось построить прогноз: {exc}")

with tab_form:
    st.subheader("Прогноз для одного автомобиля")
    with st.form("car_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Модель автомобиля", "Maruti Swift Dzire VDI")
        year = c2.number_input("Год выпуска", 1980, reference_year, min(2017, reference_year))
        km_driven = c1.number_input("Пробег, км", min_value=0, value=50000)
        mileage = c2.number_input("Расход, km/l", min_value=0.0, value=18.0)
        engine = c1.number_input("Объём двигателя, cc", min_value=0, value=1200)
        max_power = c2.number_input("Мощность, bhp", min_value=0.0, value=80.0)
        torque = c1.number_input("Крутящий момент, Nm", min_value=0.0, value=110.0)
        max_torque_rpm = c2.number_input("Обороты max torque, rpm", min_value=0.0, value=4000.0)
        seats = c1.number_input("Количество мест", min_value=1, max_value=20, value=5)
        fuel = c2.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG", "Electric"])
        seller_type = c1.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = c2.selectbox("Коробка передач", ["Manual", "Automatic"])
        owner = c1.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
        submitted = st.form_submit_button("Оценить стоимость")

    if submitted:
        row = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km_driven,
            "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
            "owner": owner, "mileage": mileage, "engine": engine,
            "max_power": max_power, "torque": torque,
            "max_torque_rpm": max_torque_rpm, "seats": seats
        }])
        try:
            prepared = prepare_features(row)
            price = model.predict(scaler.transform(prepared))[0]
            st.metric("Прогнозируемая стоимость", f"{price:,.0f}")
        except Exception as exc:
            st.error(f"Не удалось построить прогноз: {exc}")

with tab_eda:
    st.subheader("Распределения и важность признаков")
    st.write("Для EDA загрузите CSV с данными:")
    eda_file = st.file_uploader("CSV для EDA", type=["csv"], key="eda_upload")
    if eda_file is not None:
        eda = pd.read_csv(eda_file)
        numeric = eda.select_dtypes(include=np.number)
        if not numeric.empty:
            selected = st.selectbox("Числовой признак", numeric.columns.tolist())
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(numeric[selected].dropna(), kde=True, ax=ax)
            ax.set_title(f"Распределение: {selected}")
            st.pyplot(fig)
            if numeric.shape[1] > 1:
                st.write("Корреляции Пирсона")
                fig2, ax2 = plt.subplots(figsize=(10, 7))
                sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax2)
                st.pyplot(fig2)
        else:
            st.info("В файле нет числовых столбцов.")

    if hasattr(model, "coef_"):
        coef = pd.Series(model.coef_, index=feature_columns)
        coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(20)
        fig, ax = plt.subplots(figsize=(9, 6))
        coef.sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Топ-20 коэффициентов Ridge")
        ax.set_xlabel("Коэффициент для стандартизованного признака")
        st.pyplot(fig)
