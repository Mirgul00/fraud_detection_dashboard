import plotly.express as px
import plotly.graph_objects as go

def pie_chart_class_distribution(df):
    values = df['Class'].value_counts()
    fig = px.pie(values=values, names=['Normal', 'Fraud'],
                 title="Распределение классов", color_discrete_sequence=['#00CC96', '#EF553B'])
    return fig

def scatter_anomalies(df, contamination):
    sample = df.sample(2000, random_state=42)
    fig = px.scatter(
        sample, x='V1', y='V2',
        color=sample['AnomalyFlag'].map({0:'Normal',1:'Anomaly'}),
        symbol=sample['Class'].map({0:'Legit',1:'Fraud'}),
        title=f"Аномалии при contamination={contamination}",
        opacity=0.8
    )
    fig.update_layout(height=600)
    return fig
