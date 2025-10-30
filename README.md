# Fraud Detection Dashboard

**Интерактивный проект по выявлению аномалий (Fraud Detection)**  
Streamlit + IsolationForest + Plotly — интерактивный дашборд для демонстрации обнаружения мошеннических транзакций на датасете с Kaggle.

---

## 🔎 О проекте

Этот проект демонстрирует, как находить аномалии в банковских транзакциях с помощью алгоритма **Isolation Forest**.  
Включает:
- Интерактивный сайт на **Streamlit** (`app/app.py`)
- Визуализации: Pie chart, Scatter plot, Boxplot (Plotly)
- Фильтры для выбора признаков и диапазонов, регулировка `contamination`
- Интуитивные счетчики и метрики классификации (precision/recall/F1)

**Данные:** `data/creditcard.csv` (Kaggle: Credit Card Fraud Detection)

---

## 📁 Структура репозитория

