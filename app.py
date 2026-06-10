import os
import sys
import subprocess
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Add src to python path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import CreditScoringPredictor

# Page Configuration
st.set_page_config(
    page_title="RiskShield AI | Credit Risk Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Glassmorphism & Gradients)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* App Background */
    .stApp {
        background-color: #0B0F19;
    }
    
    /* Navigation Sidebar */
    [data-testid="stSidebar"] {
        background-color: #080C14;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Custom Card container */
    .card-container {
        background: rgba(22, 29, 48, 0.65);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        margin-bottom: 20px;
    }
    
    /* Glowing Title */
    .glowing-title {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        text-align: left;
        letter-spacing: -0.5px;
    }
    
    .subtitle-text {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Custom Badge Styles */
    .badge-approved {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.4);
        text-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    
    .badge-rejected {
        background: linear-gradient(135deg, #EF4444 0%, #DC2626 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.4);
        text-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Micro-animations */
    .pulse-glow-green {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse-green 2s infinite;
        border-radius: 16px;
    }
    
    .pulse-glow-red {
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7);
        animation: pulse-red 2s infinite;
        border-radius: 16px;
    }
    
    @keyframes pulse-green {
        0% {
            transform: scale(1);
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4);
        }
        70% {
            transform: scale(1.01);
            box-shadow: 0 0 0 10px rgba(16, 185, 129, 0);
        }
        100% {
            transform: scale(1);
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
        }
    }
    
    @keyframes pulse-red {
        0% {
            transform: scale(1);
            box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4);
        }
        70% {
            transform: scale(1.01);
            box-shadow: 0 0 0 10px rgba(239, 68, 68, 0);
        }
        100% {
            transform: scale(1);
            box-shadow: 0 0 0 0 rgba(239, 68, 68, 0);
        }
    }
    
    /* Recommendations Box */
    .rec-box {
        background-color: #111827;
        border-left: 4px solid #6366F1;
        padding: 15px;
        border-radius: 0 8px 8px 0;
        margin-top: 15px;
    }
    
    /* Metric styling overrides */
    div[data-testid="stMetricValue"] {
        font-weight: 700;
        color: #F8FAFC;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to check if models are built
def models_exist():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    required_files = [
        "models/preprocessor.joblib",
        "models/feature_metadata.joblib",
        "models/random_forest_model.joblib",
        "models/logistic_regression_model.joblib",
        "models/decision_tree_model.joblib",
        "models/xgboost_model.joblib"
    ]
    return all(os.path.exists(os.path.join(base_dir, f)) for f in required_files)

# Sidebar Design
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #6366F1; font-weight: 700;'>RISKSHIELD AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94A3B8; font-size: 0.9rem;'>Enterprise Risk Intelligence Platform</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    page = st.radio(
        "Navigation Menu",
        ["💳 Credit Risk Predictor", "📊 Model Benchmarks & Metrics", "🔍 Interactive Data Explorer"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### Platform Status")
    if models_exist():
        st.success("🤖 Core ML Models: ONLINE")
    else:
        st.warning("⚠️ Models: OFFLINE")
        if st.button("🔧 Initialize & Train Models", use_container_width=True):
            with st.spinner("Generating dataset and training pipelines..."):
                base_dir = os.path.dirname(os.path.abspath(__file__))
                # Run generate_dataset.py
                subprocess.run([sys.executable, os.path.join(base_dir, "data", "generate_dataset.py")], check=True)
                # Run train.py
                subprocess.run([sys.executable, os.path.join(base_dir, "src", "train.py")], check=True)
                st.rerun()
                
    st.markdown("<p style='color: #475569; font-size: 0.8rem; text-align: center; margin-top: 50px;'>CodeAlpha ML Internship Project © 2026</p>", unsafe_allow_html=True)

# Main Application Pages
if not models_exist():
    # Show onboarding if models are missing
    st.markdown("<h1 class='glowing-title'>Welcome to RiskShield AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle-text'>Deploying classification algorithms for institutional credit risk profiling</p>", unsafe_allow_html=True)
    
    st.info("👋 Welcome! The machine learning models have not been trained yet. To begin, click the **Initialize & Train Models** button in the sidebar. This will generate a realistic credit dataset, engineer features, train Logistic Regression, Decision Trees, Random Forests, and XGBoost, and save them for instant prediction.")
    
    st.image("https://images.unsplash.com/photo-1551836022-d5d88e9218df?q=80&w=800&auto=format&fit=crop", use_container_width=True, caption="Model Orchestration and Pipeline Engine")

else:
    # Load Predictor
    predictor = CreditScoringPredictor()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df_raw = pd.read_csv(os.path.join(base_dir, "data", "GermanCredit.csv"))

    if page == "💳 Credit Risk Predictor":
        st.markdown("<h1 class='glowing-title'>Credit Risk Predictor</h1>", unsafe_allow_html=True)
        st.markdown("<p class='subtitle-text'>Evaluate applicant creditworthiness using live inference engines</p>", unsafe_allow_html=True)
        
        # Split screen into inputs (left) and results (right)
        col_input, col_result = st.columns([3, 2], gap="large")
        
        with col_input:
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 📝 Applicant Financial Profile")
            
            # Subdivide inputs using columns
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age (Years)", 18, 75, 35, help="Age of the credit applicant.")
                annual_income = st.number_input("Annual Income ($)", min_value=10000, max_value=250000, value=55000, step=5000)
                employment_len = st.slider("Employment Length (Years)", 0, 40, 5, help="Years in current job.")
                home_ownership = st.selectbox("Home Ownership Status", ["Mortgage", "Rent", "Own"])
                dependents = st.selectbox("Number of Dependents", [0, 1, 2, 3, 4, 5], index=0)
            
            with c2:
                fico = st.slider("FICO Credit Score", 300, 850, 680, help="Credit score of the applicant.")
                loan_amount = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=80000, value=15000, step=1000)
                loan_purpose = st.selectbox("Loan Purpose", ["Debt Consolidation", "Home Improvement", "Education", "Personal", "Major Purchase", "Venture"])
                savings = st.number_input("Savings Account Balance ($)", min_value=0, max_value=150000, value=8000, step=500)
            
            st.markdown("---")
            st.markdown("### 📊 Credit Risk Profile Details")
            c3, c4 = st.columns(2)
            with c3:
                dti = st.slider("Debt-to-Income (DTI) Ratio", 0.0, 1.0, 0.28, step=0.01, help="Monthly debt payments divided by monthly gross income.")
            with c4:
                utilization = st.slider("Credit Card Utilization Rate", 0.0, 1.0, 0.35, step=0.01, help="Percentage of total credit lines being utilized.")
            
            payment_history = st.slider("Payment History Score", 0.0, 1.0, 0.95, step=0.01, help="Ratio of on-time payments made in past history.")
            
            st.markdown("---")
            model_choice = st.selectbox("Select ML Model Classifier", ["XGBoost", "Random Forest", "Logistic Regression", "Decision Tree"])
            
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_result:
            # Construct input dict
            raw_input = {
                'Age': age,
                'EmploymentLength': employment_len,
                'AnnualIncome': annual_income,
                'HomeOwnership': home_ownership,
                'LoanAmount': loan_amount,
                'LoanPurpose': loan_purpose,
                'CreditScore': fico,
                'DebtToIncomeRatio': dti,
                'PaymentHistory': payment_history,
                'SavingsBalance': savings,
                'Dependents': dependents,
                'CreditCardUtilization': utilization
            }
            
            # Predict
            res = predictor.predict_risk(raw_input, model_choice)
            prob = res['probability_of_default']
            score = res['risk_score']
            rating = res['risk_rating']
            
            # Apply glowing pulse style depending on classification
            glow_class = "pulse-glow-green" if rating == "Low Risk" else "pulse-glow-red"
            
            st.markdown(f"<div class='card-container {glow_class}'>", unsafe_allow_html=True)
            st.markdown("<h3 style='text-align: center; margin-bottom: 0px;'>Decision Analysis</h3>", unsafe_allow_html=True)
            
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probability of Default (%)", 'font': {'size': 16, 'color': '#94A3B8'}},
                number = {'suffix': "%", 'font': {'size': 44, 'color': '#F8FAFC'}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
                    'bar': {'color': "#6366F1"},
                    'bgcolor': "rgba(30, 41, 59, 0.5)",
                    'borderwidth': 2,
                    'bordercolor': "rgba(255, 255, 255, 0.1)",
                    'steps': [
                        {'range': [0, 25], 'color': 'rgba(16, 185, 129, 0.25)'},
                        {'range': [25, 60], 'color': 'rgba(245, 158, 11, 0.25)'},
                        {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.25)'}
                    ]
                }
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=10, r=10, t=30, b=10),
                height=240,
                font={'color': "#F8FAFC"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Executive Assessment Badge
            st.markdown("<p style='text-align: center; font-size: 1rem; color: #94A3B8; margin-bottom: 5px;'>System Assessment</p>", unsafe_allow_html=True)
            if rating == "Low Risk":
                st.markdown("<div style='text-align: center;'><span class='badge-approved'>✓ APPROVED (LOW RISK)</span></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='text-align: center;'><span class='badge-rejected'>✗ REJECTED (HIGH RISK)</span></div>", unsafe_allow_html=True)
            
            # Metrics
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Internal Risk Score", f"{score}/850", help="Simulated FICO adjusted risk score based on profile (higher is better).")
            with m2:
                # Calculate leverage ratio
                lev = round(annual_income / loan_amount, 2)
                st.metric("Income-to-Loan Ratio", f"{lev}x", help="Ratio of applicant's income to the loan size.")
                
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Recommendations Box
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 💡 Strategic Underwriting Insights")
            
            recs = []
            
            # Generate smart rules based on features
            if fico < 600:
                recs.append("❌ **Credit Score Warning**: Applicant's FICO score is in the high-risk range (< 600). Recommend requiring a co-signer or guarantor.")
            if dti > 0.4:
                recs.append("⚠️ **Leverage Alert**: Debt-to-income ratio exceeds 40%. Advise reducing current debt obligations prior to financing.")
            if utilization > 0.7:
                recs.append("💳 **Overutilization Warning**: Credit card utilization is extremely high (> 70%), signaling cash flow tightness.")
            if savings < (loan_amount * 0.2):
                recs.append("💰 **Liquidity Warning**: Cash reserves in savings account are less than 20% of the loan amount.")
            if employment_len < 2:
                recs.append("💼 **Employment Tenure**: Tenure is under 2 years. Verify stability of current income stream.")
                
            if len(recs) == 0:
                st.success("✨ Excellent profile. No adverse credit factors detected. Safe for standard underwriting pricing.")
            else:
                for r in recs:
                    st.markdown(f"<div class='rec-box'>{r}</div>", unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Model Explainability (SHAP Insights)
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 🔍 Underwriting Risk Explainability (SHAP)")
            st.markdown("<p style='font-size: 0.9rem; color: #94A3B8; margin-top: -10px; margin-bottom: 15px;'>"
                        "SHAP values measure the individual impact of each financial factor relative to the base credit default rate of 14%.</p>", unsafe_allow_html=True)
            
            with st.spinner("Calculating SHAP explainability..."):
                try:
                    from explain import CreditExplainer
                    explainer = CreditExplainer()
                    model = predictor.get_model(model_choice)
                    df_expl, base_val = explainer.explain_prediction(raw_input, model_choice, model)
                    
                    # Take top 8 factors for visual clarity
                    df_expl_top = df_expl.head(8).copy()
                    
                    # Create Plotly Horizontal Bar Chart for SHAP contributions
                    # Positive SHAP = increase risk (Red/Coral), Negative SHAP = reduce risk (Emerald/Green)
                    df_expl_top['Color'] = np.where(df_expl_top['SHAP Value'] > 0, '#EF4444', '#10B981')
                    
                    fig_shap = go.Figure(go.Bar(
                        x=df_expl_top['SHAP Value'],
                        y=df_expl_top['Feature'],
                        orientation='h',
                        marker_color=df_expl_top['Color'],
                        text=df_expl_top.apply(lambda row: f"{'+' if row['SHAP Value'] > 0 else ''}{row['SHAP Value']:.3f} (val: {row['Raw Value']})", axis=1),
                        textposition='auto',
                        textfont=dict(color='white', size=11)
                    ))
                    
                    fig_shap.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#F8FAFC"},
                        margin=dict(t=10, b=10, l=10, r=10),
                        xaxis_title="Risk Contribution (SHAP Value)",
                        yaxis=dict(autorange="reversed") # Show highest impact at top
                    )
                    
                    st.plotly_chart(fig_shap, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error computing explainability metrics: {e}")
            
            st.markdown("</div>", unsafe_allow_html=True)

    elif page == "📊 Model Benchmarks & Metrics":
        st.markdown("<h1 class='glowing-title'>Model Performance Benchmarks</h1>", unsafe_allow_html=True)
        st.markdown("<p class='subtitle-text'>Objective comparisons of Logistic Regression, Decision Trees, Random Forests, and XGBoost</p>", unsafe_allow_html=True)
        
        # Load pre-calculated comparison metrics
        results_path = os.path.join(base_dir, "models", "model_comparison_results.joblib")
        if os.path.exists(results_path):
            results = joblib.load(results_path)
            
            # 1. Performance Overview metrics comparison chart
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 🏆 Algorithm Scoring Matrix")
            
            # Construct DataFrame for plotting
            plot_data = []
            for name, metrics in results.items():
                for metric_name, val in metrics.items():
                    if metric_name != 'confusion_matrix':
                        plot_data.append({
                            'Model': name,
                            'Metric': metric_name.capitalize().replace("_", "-"),
                            'Score': val
                        })
            
            df_plot = pd.DataFrame(plot_data)
            
            # Plotly Grouped Bar Chart
            fig_bar = px.bar(
                df_plot,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                color_discrete_sequence=["#6366F1", "#A855F7", "#EC4899", "#F59E0B"],
                text_auto=".2f",
                range_y=[0, 1.05]
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#F8FAFC"},
                margin=dict(t=20, b=20, l=10, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # 2. ROC Curves & Confusion Matrices
            col_roc, col_cm = st.columns([1, 1], gap="large")
            
            with col_roc:
                st.markdown("<div class='card-container'>", unsafe_allow_html=True)
                st.markdown("### 📈 Receiver Operating Characteristic (ROC)")
                
                # Fetch preprocessing pipelines to rerun prediction probabilities
                preprocessor = joblib.load(os.path.join(base_dir, "models", "preprocessor.joblib"))
                # Prepare dataset to evaluate curves
                from data_preprocessing import prepare_data
                data_dict = prepare_data(os.path.join(base_dir, "data", "GermanCredit.csv"))
                X_test = data_dict['X_test']
                y_test = data_dict['y_test']
                
                fig_roc = go.Figure()
                from sklearn.metrics import roc_curve
                
                colors = ["#6366F1", "#A855F7", "#EC4899", "#F59E0B"]
                for i, name in enumerate(["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]):
                    filename = name.lower().replace(" ", "_") + "_model.joblib"
                    model = joblib.load(os.path.join(base_dir, "models", filename))
                    y_prob = model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    
                    fig_roc.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        name=f"{name} (AUC = {results[name]['roc_auc']:.3f})",
                        line=dict(color=colors[i], width=3)
                    ))
                    
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Random Guess',
                    line=dict(color='#475569', dash='dash')
                ))
                
                fig_roc.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#F8FAFC"},
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    margin=dict(t=20, b=20, l=10, r=10),
                    legend=dict(x=0.6, y=0.15)
                )
                
                st.plotly_chart(fig_roc, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col_cm:
                st.markdown("<div class='card-container'>", unsafe_allow_html=True)
                st.markdown("### 📊 Confusion Matrix Assessment")
                model_cm_choice = st.selectbox("Select Model Matrix", ["XGBoost", "Random Forest", "Logistic Regression", "Decision Tree"])
                
                cm = results[model_cm_choice]['confusion_matrix']
                
                # Plotly Heatmap for Confusion Matrix
                z = [[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]]
                x = ['Predicted Low Risk', 'Predicted High Risk']
                y = ['Actual Low Risk', 'Actual High Risk']
                
                # Annotations
                ann = []
                for i_y, row in enumerate(z):
                    for i_x, val in enumerate(row):
                        ann.append(dict(
                            x=x[i_x], y=y[i_y], text=str(val),
                            font=dict(color='white', size=18),
                            showarrow=False
                        ))
                
                fig_cm = go.Figure(data=go.Heatmap(
                    z=z, x=x, y=y,
                    colorscale='Cividis',
                    showscale=False
                ))
                fig_cm.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#F8FAFC"},
                    margin=dict(t=20, b=20, l=10, r=10),
                    annotations=ann
                )
                fig_cm.update_yaxes(autorange="reversed")
                
                st.plotly_chart(fig_cm, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            # 3. Feature Importance Plot
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 🗝️ Feature Importance Ranking")
            
            imp_model_choice = st.selectbox("Select Model for Feature Importance", ["Random Forest", "XGBoost"])
            
            meta_path = os.path.join(base_dir, "models", "feature_metadata.joblib")
            if os.path.exists(meta_path):
                meta = joblib.load(meta_path)
                feature_names = meta['feature_names']
                
                filename = imp_model_choice.lower().replace(" ", "_") + "_model.joblib"
                imp_model = joblib.load(os.path.join(base_dir, "models", filename))
                importances = imp_model.feature_importances_
                
                df_imp = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=True)
                
                # Keep top 12 features for visibility
                df_imp_top = df_imp.tail(12)
                
                fig_imp = px.bar(
                    df_imp_top,
                    x="Importance",
                    y="Feature",
                    orientation='h',
                    color="Importance",
                    color_continuous_scale="Viridis",
                )
                fig_imp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#F8FAFC"},
                    margin=dict(t=20, b=20, l=10, r=10),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_imp, use_container_width=True)
                
            st.markdown("</div>", unsafe_allow_html=True)
            
        else:
            st.warning("Comparison metrics not found. Please re-run model training in the sidebar.")

    elif page == "🔍 Interactive Data Explorer":
        st.markdown("<h1 class='glowing-title'>Exploratory Data Analysis</h1>", unsafe_allow_html=True)
        st.markdown("<p class='subtitle-text'>Examine correlations, distributions, and structures within raw financial datasets</p>", unsafe_allow_html=True)
        
        st.markdown("<div class='card-container'>", unsafe_allow_html=True)
        st.markdown("### 📋 Dataset Inspector")
        st.dataframe(df_raw.head(10), use_container_width=True)
        st.markdown(f"**Total records:** {df_raw.shape[0]} | **Total features:** {df_raw.shape[1]}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        c1, c2 = st.columns([1, 1], gap="large")
        
        with c1:
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 📊 Distribution of Credit Metrics")
            dist_col = st.selectbox("Select Metric to Visualize", ["CreditScore", "AnnualIncome", "DebtToIncomeRatio", "CreditCardUtilization", "SavingsBalance", "Age"])
            
            fig_dist = px.histogram(
                df_raw,
                x=dist_col,
                color="Risk",
                barmode="overlay",
                color_discrete_map={0: "#10B981", 1: "#EF4444"},
                marginal="box",
                opacity=0.75
            )
            fig_dist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#F8FAFC"},
                margin=dict(t=20, b=20, l=10, r=10),
                legend=dict(title="Credit Risk (0=Good, 1=Default)")
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with c2:
            st.markdown("<div class='card-container'>", unsafe_allow_html=True)
            st.markdown("### 🔍 Risk Factor Analysis Scatter Plot")
            
            scatter_x = st.selectbox("X-Axis Feature", ["CreditScore", "AnnualIncome", "Age", "SavingsBalance"], index=0)
            scatter_y = st.selectbox("Y-Axis Feature", ["DebtToIncomeRatio", "CreditCardUtilization", "LoanAmount", "EmploymentLength"], index=0)
            
            fig_scat = px.scatter(
                df_raw,
                x=scatter_x,
                y=scatter_y,
                color="Risk",
                color_discrete_map={0: "#10B981", 1: "#EF4444"},
                opacity=0.7,
                size="LoanAmount",
                size_max=15
            )
            fig_scat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#F8FAFC"},
                margin=dict(t=20, b=20, l=10, r=10),
                legend=dict(title="Credit Risk")
            )
            st.plotly_chart(fig_scat, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
