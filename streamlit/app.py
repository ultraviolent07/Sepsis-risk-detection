import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import os

# Page configuration
st.set_page_config(
    page_title="Sepsis Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
<style>
    .metric-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .risk-high {
        background-color: #ff4444;
        color: white;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    .risk-medium {
        background-color: #ffaa00;
        color: white;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    .risk-low {
        background-color: #00aa00;
        color: white;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# API configuration
API_URL = os.environ.get("API_URL", "http://localhost:8000")  # Change to your API URL

st.title("🏥 Early Sepsis Detection System")
st.markdown("Real-time prediction using XGBoost & LSTM models")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select Page", ["Prediction", "Dashboard", "Model Info"])

# ============ PREDICTION PAGE ============
if page == "Prediction":
    st.header("Patient Risk Assessment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Patient Information")
        patient_id = st.text_input("Patient ID", value="P001")
        age = st.number_input("Age (years)", min_value=0, max_value=150, value=45)
        gender = st.selectbox("Gender", ["Male", "Female"])
    
    with col2:
        st.subheader("Vital Signs")
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=85)
        resp_rate = st.number_input("Respiratory Rate (breaths/min)", min_value=5, max_value=60, value=16)
        temp = st.number_input("Temperature (°C)", min_value=35.0, max_value=42.0, value=37.0)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Blood Pressure")
        sys_bp = st.number_input("Systolic BP (mmHg)", min_value=60, max_value=220, value=120)
        dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=30, max_value=120, value=80)
    
    with col4:
        st.subheader("Laboratory Values")
        wbc = st.number_input("WBC (10³/µL)", min_value=1.0, max_value=50.0, value=7.5)
        lactate = st.number_input("Lactate (mmol/L)", min_value=0.0, max_value=20.0, value=1.5)
        creatinine = st.number_input("Creatinine (mg/dL)", min_value=0.1, max_value=10.0, value=0.8)
    
    # Prepare data for API
    patient_data = {
        "patient_id": patient_id,
        "age": age,
        "gender": 1 if gender == "Male" else 0,
        "hourly_readings": [{
            "HR": heart_rate,
            "Resp": resp_rate,
            "Temp": temp,
            "SBP": sys_bp,
            "DBP": dia_bp
        }]
    }
    
    if st.button("🔍 Predict Sepsis Risk", key="predict_btn"):
        try:
            with st.spinner("Analyzing patient data..."):
                # Call your API
                response = requests.post(
                    f"{API_URL}/predict",
                    json=patient_data,
                    timeout=10
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract predictions
                    xgboost_pred = result.get("xgb_score", 0)
                    lstm_pred = result.get("lstm_score", 0)
                    ensemble_pred = result.get("risk_score", 0)
                    risk_level = result.get("risk_level", "UNKNOWN")
                    
                    st.success("✅ Analysis Complete")
                    
                    # Display results
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("XGBoost", f"{xgboost_pred:.2%}", "Model 1")
                    with col2:
                        st.metric("LSTM", f"{lstm_pred:.2%}", "Model 2")
                    with col3:
                        st.metric("Risk Level", f"{risk_level}", "Ensemble")
                    
                    # Risk level
                    st.markdown("---")
                    if ensemble_pred >= 0.7:
                        st.markdown(
                            '<div class="risk-high">⚠️ HIGH RISK - Sepsis Likely</div>',
                            unsafe_allow_html=True
                        )
                        st.warning(f"**Sepsis Risk: {ensemble_pred:.1%}** - Immediate clinical evaluation recommended")
                    elif ensemble_pred >= 0.4:
                        st.markdown(
                            '<div class="risk-medium">⚠️ MEDIUM RISK - Monitor Closely</div>',
                            unsafe_allow_html=True
                        )
                        st.info(f"**Sepsis Risk: {ensemble_pred:.1%}** - Close monitoring advised")
                    else:
                        st.markdown(
                            '<div class="risk-low">✅ LOW RISK - Standard Care</div>',
                            unsafe_allow_html=True
                        )
                        st.success(f"**Sepsis Risk: {ensemble_pred:.1%}** - Continue routine monitoring")
                    
                    # Model comparison
                    st.markdown("---")
                    st.subheader("Model Comparison")
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        y=['XGBoost', 'LSTM', 'Ensemble'],
                        x=[xgboost_pred, lstm_pred, ensemble_pred],
                        orientation='h',
                        marker=dict(color=['#3498db', '#e74c3c', '#2ecc71'])
                    ))
                    fig.update_layout(
                        title="Sepsis Risk Prediction Comparison",
                        xaxis_title="Risk Probability",
                        yaxis_title="Model",
                        height=300
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                else:
                    st.error(f"API Error: {response.status_code} - {response.text}")
                    
        except requests.exceptions.ConnectionError:
            st.error(f"❌ Cannot connect to API at {API_URL}. Please check:")
            st.info("1. API server is running\n2. API_URL is correct in settings\n3. Network connectivity")
        except Exception as e:
            st.error(f"Error: {str(e)}")

# ============ DASHBOARD PAGE ============
elif page == "Dashboard":
    st.header("Patient Analytics Dashboard")
    
    try:
        # Try to fetch recent predictions from API
        response = requests.get(f"{API_URL}/history", timeout=10)
        
        if response.status_code == 200:
            history_data = response.json()
            
            if isinstance(history_data, list) and len(history_data) > 0:
                df = pd.DataFrame(history_data)
                
                # Key metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    high_risk = len(df[df.get('ensemble_prediction', 0) >= 0.7])
                    st.metric("High Risk Cases", high_risk, "Last 24h")
                
                with col2:
                    med_risk = len(df[(df.get('ensemble_prediction', 0) >= 0.4) & (df.get('ensemble_prediction', 0) < 0.7)])
                    st.metric("Medium Risk Cases", med_risk, "Last 24h")
                
                with col3:
                    low_risk = len(df[df.get('ensemble_prediction', 0) < 0.4])
                    st.metric("Low Risk Cases", low_risk, "Last 24h")
                
                with col4:
                    st.metric("Total Predictions", len(df), "Last 24h")
                
                st.markdown("---")
                
                # Charts
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_risk = go.Figure(data=[
                        go.Pie(
                            labels=['High Risk', 'Medium Risk', 'Low Risk'],
                            values=[high_risk, med_risk, low_risk],
                            marker=dict(colors=['#ff4444', '#ffaa00', '#00aa00'])
                        )
                    ])
                    fig_risk.update_layout(title="Risk Distribution")
                    st.plotly_chart(fig_risk, use_container_width=True)
                
                with col2:
                    if 'age' in df.columns:
                        fig_age = px.histogram(
                            df, x='age',
                            title="Patient Age Distribution",
                            nbins=20,
                            color_discrete_sequence=['#3498db']
                        )
                        st.plotly_chart(fig_age, use_container_width=True)
                
                # Recent predictions table
                st.subheader("Recent Predictions")
                display_df = df.head(10).copy()
                if 'ensemble_prediction' in display_df.columns:
                    display_df['Risk %'] = (display_df['ensemble_prediction'] * 100).round(1)
                st.dataframe(display_df, use_container_width=True)
            else:
                st.info("No prediction history available yet")
        else:
            st.warning("Cannot fetch prediction history")
            
    except Exception as e:
        st.info("No prediction history available. Start making predictions to see analytics.")

# ============ MODEL INFO PAGE ============
elif page == "Model Info":
    st.header("Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("XGBoost Model")
        st.write("""
        - **Algorithm**: Gradient Boosting
        - **Purpose**: Feature-based sepsis risk prediction
        - **Strengths**: Fast, interpretable, handles non-linear patterns
        - **Input**: Patient vital signs and lab values
        """)
    
    with col2:
        st.subheader("LSTM Model")
        st.write("""
        - **Algorithm**: Long Short-Term Memory (RNN)
        - **Purpose**: Temporal pattern recognition
        - **Strengths**: Captures time-series dependencies
        - **Input**: Patient data sequences over time
        """)
    
    st.markdown("---")
    st.subheader("Ensemble Approach")
    st.write("""
    The system combines both models:
    - **Weighted Average**: Balances XGBoost (70%) and LSTM (30%) predictions
    - **Confidence Score**: Higher when both models agree
    - **Risk Stratification**:
        - **High (≥70%)**: Immediate clinical evaluation
        - **Medium (40-70%)**: Close monitoring
        - **Low (<40%)**: Standard care
    """)
    
    st.markdown("---")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            st.success("✅ API Status: Online")
            api_info = response.json()
            st.json(api_info)
        else:
            st.error("❌ API Status: Offline")
    except:
        st.error("❌ Cannot reach API")
