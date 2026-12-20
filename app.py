import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Car Price Prediction (PRO)", page_icon="🚗", layout="wide")


def parse_float_unit(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(',', '', regex=False)
        .str.extract(r'(\d+\.?\d*)', expand=False)
        .astype(float)
    )


def parse_torque(series: pd.Series):
    torques, rpms = [], []
    for val in series:
        if pd.isna(val):
            torques.append(np.nan)
            rpms.append(np.nan)
            continue
        s = str(val).lower().replace(',', '')
        t_match = re.search(r'(\d+\.?\d*)', s)
        if not t_match:
            torques.append(np.nan)
            rpms.append(np.nan)
            continue
        t_val = float(t_match.group(1))
        if 'kgm' in s:
            t_val *= 9.80665
        after = re.split(r'@|at', s, maxsplit=1)
        rpm_part = after[1] if len(after) > 1 else s[t_match.end():]
        nums = [float(x) for x in re.findall(r'\d+\.?\d*', rpm_part)]
        if len(nums) == 1:
            rpm_val = nums[0]
        elif len(nums) >= 2:
            rpm_val = 0.5 * (nums[0] + nums[1])
        else:
            rpm_val = np.nan
        torques.append(t_val)
        rpms.append(rpm_val)
    return pd.Series(torques, index=series.index), pd.Series(rpms, index=series.index)


@st.cache_resource
def load_artifact(path: str = "car_price_pipeline.pickle"):
    with open(path, "rb") as f:
        return pickle.load(f)


def preprocess_and_predict(df_raw: pd.DataFrame, artifact: dict) -> np.ndarray:
    df = df_raw.copy().reset_index(drop=True)
    if 'selling_price' in df.columns:
        df = df.drop(columns=['selling_price'])

    # Parse string units if needed (works for object, str, and pyarrow string dtypes)
    for col in ['mileage', 'engine', 'max_power']:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = parse_float_unit(df[col])
    if 'torque' in df.columns and not pd.api.types.is_numeric_dtype(df['torque']):
        df['torque'], df['max_torque_rpm'] = parse_torque(df['torque'])
    elif 'max_torque_rpm' not in df.columns:
        df['max_torque_rpm'] = np.nan

    # Brand from name
    df['name'] = df['name'].astype(str).str.split().str[0].str.strip()

    # Missing value flags (matching training)
    na_cols = ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
    na_flags = df[na_cols].isna().astype(int).add_suffix('_is_na')

    # Fill NAs with train medians
    medians = artifact['train_medians']
    for col in na_cols:
        df[col] = df[col].fillna(medians[col])

    df['engine'] = df['engine'].astype(float).astype(int)
    df['seats'] = df['seats'].astype(float).astype(int)

    # Feature Engineering
    df['power_per_litre'] = df['max_power'] / (df['engine'] / 1000.0 + 1e-6)
    df['torque_per_litre'] = df['torque'] / (df['engine'] / 1000.0 + 1e-6)
    df['age'] = 2021 - df['year']
    df['age_sq'] = df['age'] ** 2
    df['log_km_driven'] = np.log1p(df['km_driven'])
    df['km_per_year'] = df['km_driven'] / (df['age'] + 1.0)

    df = pd.concat([df, na_flags], axis=1)

    cat_cols = artifact['cat_cols']
    num_cols_fe = artifact['num_cols_fe']
    ohe = artifact['ohe']
    scaler = artifact['scaler']
    ohe_cols = artifact['ohe_cols']
    model = artifact['model']

    X_cat = pd.DataFrame(ohe.transform(df[cat_cols]), columns=ohe_cols)
    X_num = pd.DataFrame(scaler.transform(df[num_cols_fe]), columns=num_cols_fe)
    X_final = pd.concat([X_num, X_cat], axis=1)

    preds = model.predict(X_final)
    if artifact.get('log_target', False):
        preds = np.expm1(preds)
    return np.maximum(preds, 0.0)


def main():
    st.title("🚗 Предсказание стоимости автомобилей")
    st.caption("ML HW1 (PRO) · Ridge Regression + Feature Engineering + Log Target (R² test = 0.8922)")

    artifact = load_artifact("car_price_pipeline.pickle")

    tab_eda, tab_predict, tab_weights = st.tabs(["📊 EDA и графики", "🔮 Инференс (прогноз)", "⚖️ Веса модели"])

    # --- TAB 1: EDA ---
    with tab_eda:
        st.subheader("Обзор обучающего датасета")
        if os.path.exists("cars_train.csv"):
            df_train = pd.read_csv("cars_train.csv")
            c1, c2, c3 = st.columns(3)
            c1.metric("Строк в cars_train.csv", f"{len(df_train):,}")
            c2.metric("Признаков", df_train.shape[1])
            c3.metric("Медианная цена", f"{df_train['selling_price'].median():,.0f}")

            col_l, col_r = st.columns(2)
            with col_l:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(np.log1p(df_train['selling_price']), bins=40, kde=True, ax=ax, color='steelblue')
                ax.set_title("Распределение log(1 + selling_price)")
                ax.set_xlabel("log1p(selling_price)")
                st.pyplot(fig)

            with col_r:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(data=df_train, x='transmission', y='selling_price', ax=ax)
                ax.set_yscale('log')
                ax.set_title("Цена (log scale) по типу КПП")
                st.pyplot(fig)

            fig, ax = plt.subplots(figsize=(8, 4))
            sns.boxplot(data=df_train, x='fuel', y='selling_price', ax=ax)
            ax.set_yscale('log')
            ax.set_title("Цена (log scale) по типу топлива")
            st.pyplot(fig)
        else:
            st.info("Загрузите `cars_train.csv` в корень репозитория, чтобы отображать графики EDA.")

    # --- TAB 2: PREDICTION ---
    with tab_predict:
        st.subheader("Получить прогноз стоимости автомобиля")
        mode = st.radio("Способ ввода данных:", ["Вручную", "Загрузить CSV"], horizontal=True)

        if mode == "Вручную":
            with st.form("single_car_form"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    name = st.text_input("Марка / название (name)", value="Maruti Swift Dzire VDI")
                    year = st.number_input("Год выпуска (year)", min_value=1990, max_value=2025, value=2017)
                    km_driven = st.number_input("Пробег, км (km_driven)", min_value=0, max_value=1_000_000, value=45000, step=1000)
                    fuel = st.selectbox("Топливо (fuel)", ["Diesel", "Petrol", "CNG", "LPG"])
                with col2:
                    seller_type = st.selectbox("Продавец (seller_type)", ["Individual", "Dealer", "Trustmark Dealer"])
                    transmission = st.selectbox("КПП (transmission)", ["Manual", "Automatic"])
                    owner = st.selectbox("Владелец (owner)", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
                    seats = st.selectbox("Мест (seats)", [2, 4, 5, 6, 7, 8, 9, 10], index=2)
                with col3:
                    mileage = st.text_input("Расход (mileage)", value="23.4 kmpl")
                    engine = st.text_input("Объём (engine)", value="1248 CC")
                    max_power = st.text_input("Мощность (max_power)", value="74 bhp")
                    torque = st.text_input("Крутящий момент (torque)", value="190Nm@ 2000rpm")
                submitted = st.form_submit_button("Рассчитать цену")

            if submitted:
                row = pd.DataFrame([{
                    'name': name, 'year': year, 'km_driven': km_driven,
                    'fuel': fuel, 'seller_type': seller_type,
                    'transmission': transmission, 'owner': owner,
                    'mileage': mileage, 'engine': engine,
                    'max_power': max_power, 'torque': torque, 'seats': seats
                }])
                pred = preprocess_and_predict(row, artifact)[0]
                st.success(f"💰 Прогнозируемая стоимость: **{pred:,.0f}**")
        else:
            uploaded = st.file_uploader("Загрузите CSV с признаками автомобилей", type=["csv"])
            if uploaded is not None:
                df_up = pd.read_csv(uploaded)
                preds = preprocess_and_predict(df_up, artifact)
                df_out = df_up.copy()
                df_out['predicted_selling_price'] = np.round(preds, 0)
                st.dataframe(df_out.head(50), use_container_width=True)
                st.download_button(
                    "Скачать результаты (CSV)",
                    df_out.to_csv(index=False).encode('utf-8'),
                    file_name="predictions.csv",
                    mime="text/csv"
                )

    # --- TAB 3: WEIGHTS ---
    with tab_weights:
        st.subheader("Важность признаков (коэффициенты Ridge)")
        feat_names = list(artifact['num_cols_fe']) + list(artifact['ohe_cols'])
        coefs = artifact['model'].coef_
        coef_df = pd.DataFrame({'feature': feat_names, 'coef': coefs, 'abs_coef': np.abs(coefs)})
        top_n = st.slider("Сколько признаков показать (по |coef|):", 10, min(40, len(coef_df)), 20)
        top_df = coef_df.sort_values('abs_coef', ascending=False).head(top_n).sort_values('coef')

        fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.3)))
        colors = ['crimson' if c < 0 else 'seagreen' for c in top_df['coef']]
        ax.barh(top_df['feature'], top_df['coef'], color=colors)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_title(f"Топ-{top_n} коэффициентов модели Ridge (в шкале log1p)")
        ax.set_xlabel("Вес (coef)")
        plt.tight_layout()
        st.pyplot(fig)


if __name__ == "__main__":
    main()
