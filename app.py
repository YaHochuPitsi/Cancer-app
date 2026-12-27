import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go

df = pd.read_csv('data.csv')
df = df.drop(columns=['id', 'Unnamed: 32'])
df['diagnosis'] = df['diagnosis'].replace({'M': 1, 'B': 0})

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

def display_predictions(input_data, model, scaler):
    input_array = np.array(list(input_data.values())).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    
    st.subheader("Результат анализа")
    
    if prediction[0] == 0:
        st.write("<span class='diagnosis bright-pink'>Доброкачественная опухоль</span>", unsafe_allow_html=True)
    else:
        st.write("<span class='diagnosis bright-purple'>Злокачественная опухоль</span>", unsafe_allow_html=True)
        
    probs = model.predict_proba(input_scaled)
    st.write(f"Вероятность доброкачественной: {probs[0][0]:.2%}")
    st.write(f"Вероятность злокачественной: {probs[0][1]:.2%}")
    st.caption("Это приложение не заменяет профессиональную диагностику.")

def add_sidebar():
    st.sidebar.header("Измерения ядер клеток")
    features = [col for col in df.columns if col != 'diagnosis']
    input_dict = {}
    for key in features:
        label = key.replace('_', ' ').title()
        input_dict[key] = st.sidebar.slider(
            label,
            min_value=float(df[key].min()),
            max_value=float(df[key].max()),
            value=float(df[key].mean())
        )
    return input_dict

def get_scaled_values_dict(values_dict):
    scaled_dict = {}
    for key, value in values_dict.items():
        max_val = df[key].max()
        min_val = df[key].min()
        scaled_value = (value - min_val) / (max_val - min_val)
        scaled_dict[key] = scaled_value
    return scaled_dict

def add_radar_chart(input_data):
    input_data = get_scaled_values_dict(input_data)
    fig = go.Figure()

    categories = ['Radius', 'Texture', 'Perimeter', 'Area', 'Smoothness', 
                  'Compactness', 'Concavity', 'Concave Points', 'Symmetry', 'Fractal Dimension']

    fig.add_trace(go.Scatterpolar(
        r=[input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
           input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
           input_data['concavity_mean'], input_data['concave points_mean'], input_data['symmetry_mean'],
           input_data['fractal_dimension_mean']],
        theta=categories,
        fill='toself',
        name='Mean',
        line_color='#f1c40f',
        fillcolor='rgba(241, 196, 15, 0.3)'
    ))

    fig.add_trace(go.Scatterpolar(
        r=[input_data['radius_se'], input_data['texture_se'], input_data['perimeter_se'], 
           input_data['area_se'], input_data['smoothness_se'], input_data['compactness_se'], 
           input_data['concavity_se'], input_data['concave points_se'], input_data['symmetry_se'], 
           input_data['fractal_dimension_se']],
        theta=categories,
        fill='toself',
        name='Standard Error',
        line_color='#ff69b4',
        fillcolor='rgba(255, 105, 180, 0.3)'
    ))

    fig.add_trace(go.Scatterpolar(
        r=[input_data['radius_worst'], input_data['texture_worst'], input_data['perimeter_worst'],
           input_data['area_worst'], input_data['smoothness_worst'], input_data['compactness_worst'],
           input_data['concavity_worst'], input_data['concave points_worst'], input_data['symmetry_worst'],
           input_data['fractal_dimension_worst']],
        theta=categories,
        fill='toself',
        name='Worst',
        line_color='#9b59b6',
        fillcolor='rgba(155, 89, 182, 0.3)'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        autosize=True
    )

    return fig

def main():
    st.set_page_config(page_title="Диагностика рака груди", page_icon=":female-doctor:", layout="wide")
    
    with open("style.css") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
        
    input_dict = add_sidebar()
    
    st.title("Диагностика рака груди")
    st.write("Добро пожаловать в приложение для диагностики рака молочной железы. Данная программа использует модель машинного обучения (логистическую регрессию) для предсказания характера опухоли на основе измерений ядер клеток. Вы можете изменять параметры в панели слева, чтобы увидеть, как меняется прогноз в режиме реального времени.")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        radar_chart = add_radar_chart(input_dict)
        st.plotly_chart(radar_chart, use_container_width=True)
        
    with col2:
        display_predictions(input_dict, model, scaler)

if __name__ == '__main__':
    main()