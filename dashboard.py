import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Credit Risk Assessment Dashboard",
    page_icon="💰",
    layout="wide"
)

# --- Helper Functions ---

@st.cache_resource
def load_model():
    """Load the trained model pipeline.pkl"""
    if not os.path.exists('credit_model.pkl'):
        return None
    try:
        pipeline = joblib.load('credit_model.pkl')
        return pipeline
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def get_explainer(_pipeline):
    """
    Get the SHAP explainer from the pipeline.
    We need to cache the explainer object.
    """
    try:
        model = _pipeline.named_steps['model']
        explainer = shap.TreeExplainer(model)
        return explainer
    except Exception as e:
        st.error(f"Error creating SHAP explainer: {e}")
        return None

def get_transformed_data(_pipeline, _input_df):
    """
    Get the preprocessed data and feature names from the pipeline.
    """
    try:
        preprocessor = _pipeline.named_steps['preprocessor']
        
        # Transform the input data
        input_transformed = preprocessor.transform(_input_df)
        
        # Get all feature names after transformation
        ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_FEATURES)
        all_feature_names = NUMERIC_FEATURES + list(ohe_feature_names)
        
        # Convert to dense array and create DataFrame
        input_transformed_dense = input_transformed.toarray()
        input_transformed_df = pd.DataFrame(input_transformed_dense, columns=all_feature_names)
        
        return input_transformed_df, all_feature_names
    except Exception as e:
        st.error(f"Error transforming input data: {e}")
        return None, None

def plot_shap_force(_explainer, _shap_values, _transformed_df):
    """
    Plot the SHAP force plot for a single prediction.
    """
    try:
        # We use shap_values[1] for the positive class (Default)
        st.subheader("Prediction Explanation (Local)")
        st.write("This plot shows which factors pushed the prediction from the 'base value' (average prediction) towards the final risk score. Red factors increase risk, blue factors decrease risk.")
        
        # We need to set matplotlib=True for st.pyplot()
        force_plot = shap.force_plot(
            _explainer.expected_value[1],
            _shap_values[1][0, :],
            _transformed_df.iloc[0, :],
            matplotlib=True,
            show=False,
            text_rotation=10
        )
        st.pyplot(force_plot, bbox_inches='tight')
        plt.close()

    except Exception as e:
        st.error(f"Error generating SHAP force plot: {e}")


# --- Load Assets ---
pipeline = load_model()

# Define features based on the training script
NUMERIC_FEATURES = ['INCOME', 'LOAN_AMOUNT', 'CREDIT_SCORE', 'AGE', 'EMPLOYMENT_YEARS']
CATEGORICAL_FEATURES = ['HOME_OWNERSHIP', 'LOAN_PURPOSE', 'HAS_PREVIOUS_DEFAULT']

# --- Main Application ---
st.title("💰 Credit Risk Assessment Dashboard")
st.write("Enter applicant details in the sidebar to get a real-time risk assessment.")

# --- Sidebar for User Inputs ---
st.sidebar.header("Applicant Information")

if pipeline is None:
    st.error("Model file 'credit_model.pkl' not found. Please run `model_training.py` first.")
    st.stop()

with st.sidebar:
    # Numeric Inputs
    income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=10000, step=500)
    credit_score = st.number_input("Credit Score (300-850)", min_value=300, max_value=850, value=650, step=1)
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    employment_years = st.number_input("Years of Employment", min_value=0, max_value=50, value=5, step=1)

    # Categorical Inputs
    home_ownership = st.selectbox("Home Ownership", options=['RENT', 'MORTGAGE', 'OWN'])
    loan_purpose = st.selectbox("Loan Purpose", options=['DEBT_CONSOLIDATION', 'CREDIT_CARD', 'HOME_IMPROVEMENT', 'OTHER'])
    has_previous_default = st.selectbox("Has Previous Default?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    # Assess Button
    assess_button = st.button("Assess Risk", type="primary", use_container_width=True)


# --- Main Panel for Results ---
if assess_button:
    with st.spinner("Assessing risk..."):
        # 1. Create DataFrame from inputs
        input_data = {
            'INCOME': [income],
            'LOAN_AMOUNT': [loan_amount],
            'CREDIT_SCORE': [credit_score],
            'AGE': [age],
            'EMPLOYMENT_YEARS': [employment_years],
            'HOME_OWNERSHIP': [home_ownership],
            'LOAN_PURPOSE': [loan_purpose],
            'HAS_PREVIOUS_DEFAULT': [has_previous_default]
        }
        input_df = pd.DataFrame(input_data)
        
        # Ensure correct types for categorical features
        for col in CATEGORICAL_FEATURES:
            input_df[col] = input_df[col].astype('category')

        # 2. Get Prediction
        try:
            # predict_proba returns [prob_class_0, prob_class_1]
            prediction_proba = pipeline.predict_proba(input_df)[0]
            risk_score = prediction_proba[1] # Probability of default
            
            # 3. Display Results
            st.header("Risk Assessment Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Risk Score")
                # Format risk score
                if risk_score > 0.5:
                    color = "red"
                elif risk_score > 0.2:
                    color = "orange"
                else:
                    color = "green"
                    
                st.markdown(
                    f"""
                    <div style="text-align: center;">
                        <h1 style="color: {color}; font-size: 4.5rem; margin: 0;">{risk_score:.1%}</h1>
                        <p style="font-size: 1.1rem; margin: 0;">Probability of Default</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col2:
                st.subheader("Recommendation")
                # Determine recommendation
                if risk_score > 0.5:
                    recommendation = "High Risk"
                    emoji = "👎"
                    details = "Recommend **Deny** or manual review. High probability of default."
                elif risk_score > 0.2:
                    recommendation = "Medium Risk"
                    emoji = "🤔"
                    details = "Recommend **Manual Review**. Applicant shows some risk factors."
                else:
                    recommendation = "Low Risk"
                    emoji = "👍"
                    details = "Recommend **Approve**. Applicant appears to be a safe bet."
                
                st.markdown(
                    f"""
                    <div style="text-align: center;">
                        <h1 style="font-size: 4.5rem; margin: 0;">{emoji}</h1>
                        <p style="font-size: 1.5rem; font-weight: bold; margin: 0;">{recommendation}</p>
                        <p style="font-size: 1.1rem; margin-top: 10px;">{details}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.divider()

            # 4. Generate SHAP Explanation
            # Get the SHAP explainer (cached)
            explainer = get_explainer(pipeline)
            
            if explainer:
                # Get the preprocessed data and feature names
                transformed_df, feature_names = get_transformed_data(pipeline, input_df)
                
                if transformed_df is not None:
                    # Calculate SHAP values for the single input
                    shap_values = explainer.shap_values(transformed_df)
                    
                    # Plot the force plot
                    plot_shap_force(explainer, shap_values, transformed_df)
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            
# --- Default View / Global Explanation ---
else:
    st.header("Global Model Insights")
    st.write("This plot shows the most important factors the model uses to make decisions across all applicants. Longer bars indicate features with a greater impact.")
    
    if os.path.exists('shap_summary.png'):
        st.image('shap_summary.png', caption="SHAP Summary Plot - Overall Feature Importance")
    else:
        st.info("Run `model_training.py` to generate the global feature importance plot (`shap_summary.png`).")