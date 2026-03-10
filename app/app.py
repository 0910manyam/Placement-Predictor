"""
Student Placement Prediction Web App
Built with Streamlit

This app predicts whether a student will be placed based on their academic scores.
"""

import streamlit as st
import pickle
import numpy as np
import os

# Set page configuration
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'placement_model.pkl')
    try:
        with open(model_path, 'rb') as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error("Model file not found!")
        return None

model = load_model()

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #fafafa;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #4CAF50 0%, #45a049 100%);
        color: white;
        padding: 15px;
        border: none;
        border-radius: 10px;
        font-size: 18px;
        font-weight: bold;
        margin-top: 20px;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #45a049 0%, #3d8b40 100%);
    }
    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 20px;
        margin: 20px 0;
    }
    .success-box {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 2px solid #28a745;
        color: #155724;
    }
    .warning-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%);
        border: 2px solid #ffc107;
        color: #856404;
    }
    .error-box {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 2px solid #dc3545;
        color: #721c24;
    }
    .input-section {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        text-align: center;
    }
    div[data-testid="stNumberInput"] input {
        font-size: 18px;
        padding: 10px;
    }
    h1 {
        color: #1e3a5f !important;
        text-align: center;
        font-size: 48px !important;
        font-weight: 800 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# Main title using Streamlit's native heading
st.title("🎓 Student Placement Predictor")
st.markdown("Enter your academic scores to predict placement chances")

# Input Section
st.markdown('<div class="input-section">', unsafe_allow_html=True)

# Two columns for inputs
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 👤 Personal Info")
    gender = st.selectbox("Gender", ["Male", "Female"])
    gender_encoded = 1 if gender == "Male" else 0
    
    st.markdown("#### 📚 SSC (10th)")
    ssc_p = st.number_input("SSC Percentage", min_value=40.0, max_value=100.0, value=65.0, step=0.5)
    
    st.markdown("#### 🎓 Degree (UG)")
    degree_p = st.number_input("Degree Percentage", min_value=40.0, max_value=100.0, value=65.0, step=0.5)

with col2:
    st.markdown("#### 💼 Experience")
    workex = st.selectbox("Work Experience", ["No", "Yes"])
    workex_encoded = 1 if workex == "Yes" else 0
    
    st.markdown("#### 🏫 HSC (12th)")
    hsc_p = st.number_input("HSC Percentage", min_value=40.0, max_value=100.0, value=65.0, step=0.5)
    
    st.markdown("#### 📈 MBA")
    mba_p = st.number_input("MBA Percentage", min_value=40.0, max_value=100.0, value=65.0, step=0.5)

st.markdown('</div>', unsafe_allow_html=True)

# Prediction button
if st.button("Predict My Chances 🚀"):
    if model is not None:
        # Create feature array
        features = np.array([[gender_encoded, ssc_p, hsc_p, degree_p, workex_encoded, mba_p]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Get probabilities
        not_placed_prob = prediction_proba[0] * 100
        placed_prob = prediction_proba[1] * 100
        
        st.markdown("---")
        
        # Display results based on probability
        if placed_prob >= 60:
            st.markdown(f'''
            <div class="result-box success-box">
                <h2>✅ Good Chances of Placement!</h2>
                <p><strong>Placement Probability: {placed_prob:.1f}%</strong></p>
                <p>Not Placement: {not_placed_prob:.1f}%</p>
            </div>
            ''', unsafe_allow_html=True)
            
        elif placed_prob >= 35:
            st.markdown(f'''
            <div class="result-box warning-box">
                <h2>⚠️ Moderate Chances</h2>
                <p><strong>Placement Probability: {placed_prob:.1f}%</strong></p>
                <p>Not Placement: {not_placed_prob:.1f}%</p>
            </div>
            ''', unsafe_allow_html=True)
            
        else:
            st.markdown(f'''
            <div class="result-box error-box">
                <h2>❌ Low Chances of Placement</h2>
                <p><strong>Placement Probability: {placed_prob:.1f}%</strong></p>
                <p>Not Placement: {not_placed_prob:.1f}%</p>
            </div>
            ''', unsafe_allow_html=True)
        
        # Show probability bar
        st.markdown("#### 📊 Probability Breakdown")
        prog_col1, prog_col2 = st.columns([int(placed_prob), int(not_placed_prob)])
        with prog_col1:
            st.markdown(f'''
            <div style='background-color: #28a745; color: white; padding: 15px; text-align: center; border-radius: 10px;'>
                <strong>Placed</strong><br>{placed_prob:.1f}%
            </div>
            ''', unsafe_allow_html=True)
        with prog_col2:
            st.markdown(f'''
            <div style='background-color: #dc3545; color: white; padding: 15px; text-align: center; border-radius: 10px;'>
                <strong>Not Placed</strong><br>{not_placed_prob:.1f}%
            </div>
            ''', unsafe_allow_html=True)
        
        # Tips
        if placed_prob < 60:
            st.info("💡 Tips: Focus on improving your scores and gain work experience!")
        
    else:
        st.error("Model not loaded properly")

# Model info
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 20px;'>
    <strong>Model:</strong> Random Forest Classifier | 
    <strong>Accuracy:</strong> ~92% |
    <strong>CV Score:</strong> ~92%
</div>
""", unsafe_allow_html=True)


