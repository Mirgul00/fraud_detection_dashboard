import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
import plotly.express as px

# --- Настройка страницы ---
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# --- Тёмная тема ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #1C1C2E;
        color: #F0F0F0;
    }
    .stSidebar {
        background-color: #2A2A44;
        color: #F0F0F0;
    }
    </style>
    """, unsafe_allow_html=True
)

st.title("💳 Интерактивное обнаружение мошеннических транзакций")
st.markdown("Проект с интерактивными фильтрами, графиками и метриками модели")

# --- Загрузка данных ---
@st.cache_data
def load_data():
    df = pd.read_csv("../data/creditcard.csv")
    df['Amount_scaled'] = StandardScaler().fit_transform(df[['Amount']])
    df = df.drop(columns=['Time', 'Amount'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Файл creditcard.csv не найден! Положите его в папку data/")
    st.stop()

df_filtered = df.copy()

# --- Основные графики ---
st.subheader("📊 Распределение классов")
fraud_count = df_filtered['Class'].value_counts()
fig1 = px.pie(values=fraud_count.values, names=['Normal','Fraud'],
              title="Нормальные vs Мошеннические транзакции",
              color_discrete_sequence=['#00FFFF','#FF6F61'])
st.plotly_chart(fig1, use_container_width=True)

st.subheader("📈 Scatter plot")
x_axis = st.selectbox("Выберите X", df_filtered.columns[:-2], index=0)
y_axis = st.selectbox("Выберите Y", df_filtered.columns[:-2], index=1)

sample = df_filtered.sample(min(2000,len(df_filtered)), random_state=42)
fig2 = px.scatter(
    sample, x=x_axis, y=y_axis,
    color=sample['Class'].map({0:'Normal',1:'Fraud'}),
    symbol=sample['Class'].map({0:'Normal',1:'Fraud'}),
    opacity=0.8,
    color_discrete_map={'Normal':'#00FFFF','Fraud':'#FF6F61'},
    title=f"Scatter plot по {x_axis} и {y_axis}"
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("📊 Boxplot суммы транзакций")
fig3 = px.box(sample, x='Class', y='Amount_scaled',
              color='Class', color_discrete_map={0:'#00FFFF',1:'#FF6F61'},
              labels={'Class':'Класс','Amount_scaled':'Сумма (масштаб)'},
              title="Boxplot суммы транзакций")
st.plotly_chart(fig3, use_container_width=True)

# --- Фильтры в отдельном блоке ---
with st.expander("🛠 Фильтры и настройки анализа"):
    st.write("Выберите признаки и диапазоны для фильтрации транзакций")

    features_to_filter = st.multiselect(
        "Выберите признаки для фильтрации (V1–V28)",
        df.columns[:-2],
        default=['V1','V2']
    )

    filter_values = {}
    for feature in features_to_filter:
        min_val, max_val = float(df[feature].min()), float(df[feature].max())
        filter_values[feature] = st.slider(
            f"{feature} диапазон",
            min_val, max_val,
            (min_val, max_val)
        )

    contamination = st.slider("Уровень подозрительности (contamination)", 0.001, 0.02, 0.002, 0.001)

    apply_filter = st.button("Применить фильтры")
    if apply_filter:
        df_filtered = df.copy()
        for feature, (low, high) in filter_values.items():
            df_filtered = df_filtered[(df_filtered[feature] >= low) & (df_filtered[feature] <= high)]
        st.success(f"Фильтры применены: {df_filtered.shape[0]} строк выбрано")

# --- Модель Isolation Forest ---
iso = IsolationForest(contamination=contamination, random_state=42)
X = df_filtered.drop(columns=['Class'])
iso.fit(X)
df_filtered['AnomalyFlag'] = np.where(iso.predict(X) == -1, 1, 0)

# --- Интуитивные счётчики ---
true_fraud = df_filtered[(df_filtered['AnomalyFlag']==1) & (df_filtered['Class']==1)].shape[0]
false_alarm = df_filtered[(df_filtered['AnomalyFlag']==1) & (df_filtered['Class']==0)].shape[0]
missed_fraud = df_filtered[(df_filtered['AnomalyFlag']==0) & (df_filtered['Class']==1)].shape[0]
total_fraud = df_filtered[df_filtered['Class']==1].shape[0]
total_normal = df_filtered[df_filtered['Class']==0].shape[0]

st.subheader("📌 Интуитивные показатели")
st.write(f"✅ Реально поймано мошенничеств: {true_fraud} из {total_fraud}")
st.write(f"⚠️ Ложных тревог: {false_alarm} из {total_normal}")
st.write(f"❌ Пропущенные мошенничества: {missed_fraud}")

# --- Метрики классификации ---
y_true = df_filtered['Class']
y_pred = df_filtered['AnomalyFlag']

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

st.subheader("📊 Метрики классификации")
st.write(f"Precision (точность): {precision:.2f}")
st.write(f"Recall (полнота): {recall:.2f}")
st.write(f"F1-score: {f1:.2f}")

