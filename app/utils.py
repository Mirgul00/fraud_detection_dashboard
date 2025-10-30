import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import numpy as np

def load_data(path='../data/creditcard.csv'):
    df = pd.read_csv(path)
    df['Amount_scaled'] = StandardScaler().fit_transform(df[['Amount']])
    df = df.drop(columns=['Time', 'Amount'])
    return df

def run_isolation_forest(df, contamination):
    iso = IsolationForest(contamination=contamination, random_state=42)
    X = df.drop(columns=['Class'])
    df['AnomalyFlag'] = np.where(iso.fit_predict(X) == -1, 1, 0)
    return df
