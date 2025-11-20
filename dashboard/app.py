"""
Streamlit Dashboard for Employee Attrition Prediction
Interactive web interface for predictions and analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import requests
import json

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .high-risk {
        color: #d62728;
        font-weight: bold;
    }
    .medium-risk {
        color: #ff7f0e;
        font-weight: bold;
    }
    .low-risk {
        color: #2ca02c;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">👥 Employee Attrition Predictor</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Single Prediction", "Batch Prediction", "Dashboard Analytics", "Model Info"]
)

# API Configuration
API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000")
API_AVAILABLE = False

# Check API connection
try:
    response = requests.get(f"{API_URL}/health", timeout=2)
    if response.status_code == 200:
        API_AVAILABLE = True
        st.sidebar.success("✅ API Connected")
    else:
        st.sidebar.error("❌ API Not Available")
except:
    st.sidebar.warning("⚠️ API Not Running")
    st.sidebar.info("Start API with: `python api/app.py`")

# Load data for analytics
@st.cache_data
def load_employee_data():
    """Load employee data for analytics"""
    try:
        df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_data
def load_predictions():
    """Load saved predictions"""
    try:
        df = pd.read_csv('results/csv/employee_predictions_detailed.csv')
        return df
    except FileNotFoundError:
        return None

# Single Prediction Page
if page == "Single Prediction":
    st.header("🔮 Single Employee Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Employee Information")
        
        # Form for employee data
        with st.form("prediction_form"):
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            business_travel = st.selectbox("Business Travel", 
                ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
            department = st.selectbox("Department", 
                ["Sales", "Research & Development", "Human Resources"])
            distance_from_home = st.number_input("Distance from Home (miles)", 
                min_value=0, value=5)
            education = st.slider("Education Level", 1, 5, 3)
            education_field = st.selectbox("Education Field",
                ["Life Sciences", "Medical", "Marketing", "Technical Degree", 
                 "Other", "Human Resources"])
            environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
            gender = st.selectbox("Gender", ["Male", "Female"])
            job_involvement = st.slider("Job Involvement", 1, 4, 3)
            job_level = st.slider("Job Level", 1, 5, 2)
            job_role = st.selectbox("Job Role",
                ["Sales Executive", "Research Scientist", "Laboratory Technician",
                 "Manufacturing Director", "Healthcare Representative", "Manager",
                 "Sales Representative", "Research Director", "Human Resources"])
            job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
            marital_status = st.selectbox("Marital Status", 
                ["Single", "Married", "Divorced"])
            monthly_income = st.number_input("Monthly Income ($)", 
                min_value=0, value=5000)
            num_companies_worked = st.number_input("Number of Companies Worked", 
                min_value=0, value=2)
            overtime = st.selectbox("Overtime", ["Yes", "No"])
            percent_salary_hike = st.number_input("Percent Salary Hike", 
                min_value=0, value=15)
            relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
            stock_option_level = st.slider("Stock Option Level", 0, 3, 1)
            total_working_years = st.number_input("Total Working Years", 
                min_value=0, value=10)
            training_times_last_year = st.number_input("Training Times Last Year", 
                min_value=0, value=2)
            work_life_balance = st.slider("Work-Life Balance", 1, 4, 3)
            years_at_company = st.number_input("Years at Company", 
                min_value=0, value=5)
            years_in_current_role = st.number_input("Years in Current Role", 
                min_value=0, value=3)
            years_since_last_promotion = st.number_input("Years Since Last Promotion", 
                min_value=0, value=2)
            years_with_curr_manager = st.number_input("Years with Current Manager", 
                min_value=0, value=3)
            
            submitted = st.form_submit_button("Predict Attrition Risk")
    
    with col2:
        st.subheader("Prediction Results")
        
        if submitted and API_AVAILABLE:
            # Prepare data for API
            employee_data = {
                "Age": age,
                "BusinessTravel": business_travel,
                "DailyRate": 1000,  # Default values
                "Department": department,
                "DistanceFromHome": distance_from_home,
                "Education": education,
                "EducationField": education_field,
                "EmployeeCount": 1,
                "EnvironmentSatisfaction": environment_satisfaction,
                "Gender": gender,
                "HourlyRate": 50,
                "JobInvolvement": job_involvement,
                "JobLevel": job_level,
                "JobRole": job_role,
                "JobSatisfaction": job_satisfaction,
                "MaritalStatus": marital_status,
                "MonthlyIncome": monthly_income,
                "MonthlyRate": 20000,
                "NumCompaniesWorked": num_companies_worked,
                "OverTime": overtime,
                "PercentSalaryHike": percent_salary_hike,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": relationship_satisfaction,
                "StandardHours": 80,
                "StockOptionLevel": stock_option_level,
                "TotalWorkingYears": total_working_years,
                "TrainingTimesLastYear": training_times_last_year,
                "WorkLifeBalance": work_life_balance,
                "YearsAtCompany": years_at_company,
                "YearsInCurrentRole": years_in_current_role,
                "YearsSinceLastPromotion": years_since_last_promotion,
                "YearsWithCurrManager": years_with_curr_manager
            }
            
            try:
                response = requests.post(f"{API_URL}/predict", json=employee_data)
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display results
                    prob = result['probability']
                    risk_level = result['risk_level']
                    
                    # Risk level color
                    if risk_level == "High":
                        risk_class = "high-risk"
                    elif risk_level == "Medium":
                        risk_class = "medium-risk"
                    else:
                        risk_class = "low-risk"
                    
                    st.markdown(f"### Prediction: {result['prediction']}")
                    st.markdown(f"### Risk Level: <span class='{risk_class}'>{risk_level} Risk</span>", 
                               unsafe_allow_html=True)
                    
                    # Probability gauge
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Attrition Probability (%)"},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 40], 'color': "lightgreen"},
                                {'range': [40, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "lightcoral"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 70
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.metric("Probability", f"{prob:.2%}")
                    st.metric("Confidence", result['confidence'])
                    
                    # Recommendations
                    st.subheader("💡 Recommendations")
                    if risk_level == "High":
                        st.warning("⚠️ This employee is at HIGH RISK of leaving. Immediate action recommended:")
                        st.write("""
                        - Schedule one-on-one meeting
                        - Review compensation and benefits
                        - Assess work-life balance
                        - Discuss career development opportunities
                        - Consider retention bonus or promotion
                        """)
                    elif risk_level == "Medium":
                        st.info("ℹ️ This employee is at MEDIUM RISK. Monitor closely:")
                        st.write("""
                        - Regular check-ins
                        - Address any concerns proactively
                        - Ensure job satisfaction
                        - Provide growth opportunities
                        """)
                    else:
                        st.success("✅ This employee is at LOW RISK. Continue current engagement strategies.")
                        
                else:
                    st.error(f"API Error: {response.text}")
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
        
        elif submitted and not API_AVAILABLE:
            st.error("⚠️ API is not available. Please start the API server first.")
            st.code("python api/app.py", language="bash")
        
        elif not submitted:
            st.info("👈 Fill out the form and click 'Predict Attrition Risk' to get predictions")

# Batch Prediction Page
elif page == "Batch Prediction":
    st.header("📊 Batch Prediction")
    
    st.write("Upload a CSV file with employee data to get predictions for multiple employees.")
    st.info("💡 **CSV Format**: Your CSV should contain employee data with columns matching the API schema. See the form in 'Single Prediction' for required fields.")
    
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        st.subheader("📋 Uploaded Data Preview")
        st.write(f"**Total rows:** {len(df)}")
        st.dataframe(df.head(10))
        
        # Show required columns
        required_columns = [
            "Age", "BusinessTravel", "Department", "DistanceFromHome", "Education",
            "EducationField", "EnvironmentSatisfaction", "Gender", "JobInvolvement",
            "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus", "MonthlyIncome",
            "NumCompaniesWorked", "OverTime", "PercentSalaryHike", "PerformanceRating",
            "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
            "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
            "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.warning(f"⚠️ **Missing columns:** {', '.join(missing_columns)}")
            st.info("💡 You can add default values for missing columns, or the API will use defaults.")
        
        if API_AVAILABLE and st.button("🔮 Predict All", type="primary"):
            with st.spinner("Processing predictions... This may take a moment."):
                try:
                    # Prepare data for API
                    predictions_list = []
                    results_data = []
                    
                    # Add default values for missing columns
                    defaults = {
                        "DailyRate": 1000,
                        "EmployeeCount": 1,
                        "HourlyRate": 50,
                        "MonthlyRate": 20000,
                        "StandardHours": 80,
                        "PerformanceRating": 3
                    }
                    
                    for idx, row in df.iterrows():
                        employee_data = row.to_dict()
                        
                        # Add defaults for missing columns
                        for key, value in defaults.items():
                            if key not in employee_data:
                                employee_data[key] = value
                        
                        # Convert to proper types
                        employee_data = {
                            "Age": int(employee_data.get("Age", 35)),
                            "BusinessTravel": str(employee_data.get("BusinessTravel", "Travel_Rarely")),
                            "DailyRate": int(employee_data.get("DailyRate", 1000)),
                            "Department": str(employee_data.get("Department", "Sales")),
                            "DistanceFromHome": int(employee_data.get("DistanceFromHome", 5)),
                            "Education": int(employee_data.get("Education", 3)),
                            "EducationField": str(employee_data.get("EducationField", "Life Sciences")),
                            "EmployeeCount": int(employee_data.get("EmployeeCount", 1)),
                            "EnvironmentSatisfaction": int(employee_data.get("EnvironmentSatisfaction", 3)),
                            "Gender": str(employee_data.get("Gender", "Male")),
                            "HourlyRate": int(employee_data.get("HourlyRate", 50)),
                            "JobInvolvement": int(employee_data.get("JobInvolvement", 3)),
                            "JobLevel": int(employee_data.get("JobLevel", 2)),
                            "JobRole": str(employee_data.get("JobRole", "Sales Executive")),
                            "JobSatisfaction": int(employee_data.get("JobSatisfaction", 3)),
                            "MaritalStatus": str(employee_data.get("MaritalStatus", "Married")),
                            "MonthlyIncome": int(employee_data.get("MonthlyIncome", 5000)),
                            "MonthlyRate": int(employee_data.get("MonthlyRate", 20000)),
                            "NumCompaniesWorked": int(employee_data.get("NumCompaniesWorked", 2)),
                            "OverTime": str(employee_data.get("OverTime", "No")),
                            "PercentSalaryHike": int(employee_data.get("PercentSalaryHike", 15)),
                            "PerformanceRating": int(employee_data.get("PerformanceRating", 3)),
                            "RelationshipSatisfaction": int(employee_data.get("RelationshipSatisfaction", 3)),
                            "StandardHours": int(employee_data.get("StandardHours", 80)),
                            "StockOptionLevel": int(employee_data.get("StockOptionLevel", 1)),
                            "TotalWorkingYears": int(employee_data.get("TotalWorkingYears", 10)),
                            "TrainingTimesLastYear": int(employee_data.get("TrainingTimesLastYear", 2)),
                            "WorkLifeBalance": int(employee_data.get("WorkLifeBalance", 3)),
                            "YearsAtCompany": int(employee_data.get("YearsAtCompany", 5)),
                            "YearsInCurrentRole": int(employee_data.get("YearsInCurrentRole", 3)),
                            "YearsSinceLastPromotion": int(employee_data.get("YearsSinceLastPromotion", 2)),
                            "YearsWithCurrManager": int(employee_data.get("YearsWithCurrManager", 3))
                        }
                        
                        # Make API call
                        try:
                            response = requests.post(f"{API_URL}/predict", json=employee_data, timeout=10)
                            if response.status_code == 200:
                                result = response.json()
                                predictions_list.append(result)
                                
                                # Combine original data with predictions
                                result_row = row.to_dict()
                                result_row['Prediction'] = result['prediction']
                                result_row['Attrition_Probability'] = result['probability']
                                result_row['Risk_Level'] = result['risk_level']
                                result_row['Confidence'] = result['confidence']
                                results_data.append(result_row)
                            else:
                                st.error(f"Error for row {idx+1}: {response.text}")
                        except Exception as e:
                            st.error(f"Error processing row {idx+1}: {str(e)}")
                    
                    if results_data:
                        # Create results DataFrame
                        results_df = pd.DataFrame(results_data)
                        
                        st.success(f"✅ **Predictions Complete!** Processed {len(results_df)} employees.")
                        
                        # Display summary statistics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            total = len(results_df)
                            st.metric("Total Employees", total)
                        
                        with col2:
                            predicted_leave = len(results_df[results_df['Prediction'] == 'Likely to Leave'])
                            st.metric("Predicted to Leave", predicted_leave, f"{predicted_leave/total*100:.1f}%")
                        
                        with col3:
                            high_risk = len(results_df[results_df['Risk_Level'] == 'High'])
                            st.metric("High Risk", high_risk, f"{high_risk/total*100:.1f}%")
                        
                        with col4:
                            avg_prob = results_df['Attrition_Probability'].mean()
                            st.metric("Avg Risk Probability", f"{avg_prob:.2%}")
                        
                        # Display results table
                        st.subheader("📊 Prediction Results")
                        
                        # Sort by risk (highest first)
                        results_df_sorted = results_df.sort_values('Attrition_Probability', ascending=False)
                        
                        # Select key columns to display
                        display_columns = ['Prediction', 'Risk_Level', 'Attrition_Probability', 'Confidence']
                        # Add original columns if they exist
                        original_cols = ['EmployeeNumber', 'Age', 'Department', 'JobRole', 'MonthlyIncome']
                        for col in original_cols:
                            if col in results_df_sorted.columns:
                                display_columns.insert(-4, col)
                        
                        st.dataframe(
                            results_df_sorted[display_columns],
                            use_container_width=True,
                            height=400
                        )
                        
                        # Download button
                        csv = results_df_sorted.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="batch_predictions_results.csv",
                            mime="text/csv"
                        )
                        
                        # Visualizations
                        st.subheader("📈 Visualizations")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Risk level distribution
                            risk_counts = results_df['Risk_Level'].value_counts()
                            fig = px.pie(
                                values=risk_counts.values,
                                names=risk_counts.index,
                                title="Risk Level Distribution",
                                color_discrete_map={
                                    'High': '#d62728',
                                    'Medium': '#ff7f0e',
                                    'Low': '#2ca02c'
                                }
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with col2:
                            # Probability distribution
                            fig = px.histogram(
                                results_df,
                                x='Attrition_Probability',
                                nbins=20,
                                title="Attrition Probability Distribution",
                                labels={'Attrition_Probability': 'Probability', 'count': 'Number of Employees'}
                            )
                            fig.add_vline(x=0.7, line_dash="dash", line_color="red", 
                                         annotation_text="High Risk Threshold")
                            fig.add_vline(x=0.4, line_dash="dash", line_color="orange",
                                         annotation_text="Medium Risk Threshold")
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # High-risk employees table
                        high_risk_df = results_df_sorted[results_df_sorted['Risk_Level'] == 'High']
                        if len(high_risk_df) > 0:
                            st.subheader("🔴 High-Risk Employees (Require Immediate Attention)")
                            st.dataframe(
                                high_risk_df[display_columns].head(20),
                                use_container_width=True
                            )
                            
                            if len(high_risk_df) > 20:
                                st.info(f"Showing top 20 of {len(high_risk_df)} high-risk employees. Download full results to see all.")
                        
                except Exception as e:
                    st.error(f"❌ Error during batch prediction: {str(e)}")
                    st.exception(e)
        
        elif not API_AVAILABLE:
            st.warning("⚠️ **API is not available.** Please start the API server first.")
            st.code("uvicorn api.app:app --reload", language="bash")
            st.info("Once the API is running, refresh this page.")

# Dashboard Analytics Page
elif page == "Dashboard Analytics":
    st.header("📈 Dashboard Analytics")
    
    predictions_df = load_predictions()
    
    if predictions_df is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total = len(predictions_df)
            st.metric("Total Employees", total)
        
        with col2:
            high_risk = len(predictions_df[predictions_df['Risk_Level'] == 'High Risk'])
            st.metric("High Risk", high_risk, f"{high_risk/total*100:.1f}%")
        
        with col3:
            predicted_leave = len(predictions_df[predictions_df['Prediction_Status'] == 'Likely to Leave'])
            st.metric("Predicted to Leave", predicted_leave, f"{predicted_leave/total*100:.1f}%")
        
        with col4:
            avg_prob = predictions_df['Attrition_Probability'].mean()
            st.metric("Avg Risk Probability", f"{avg_prob:.2%}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk level distribution
            risk_counts = predictions_df['Risk_Level'].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                        title="Risk Level Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Probability distribution
            fig = px.histogram(predictions_df, x='Attrition_Probability',
                             nbins=30, title="Attrition Probability Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        # High-risk employees table
        st.subheader("🔴 High-Risk Employees")
        high_risk_df = predictions_df[predictions_df['Risk_Level'] == 'High Risk'].head(20)
        st.dataframe(high_risk_df[['EmployeeNumber', 'Prediction_Status', 
                                   'Attrition_Probability', 'Department', 
                                   'JobRole', 'MonthlyIncome']])
        
    else:
        st.warning("No prediction data available. Run the prediction script first.")

# Model Info Page
elif page == "Model Info":
    st.header("ℹ️ Model Information")
    
    st.subheader("Model Performance")
    
    try:
        results_df = pd.read_csv('results/csv/model_comparison_results.csv')
        st.dataframe(results_df)
        
        # Performance chart
        fig = px.bar(results_df, x='Model', y='ROC-AUC',
                    title="Model ROC-AUC Comparison")
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.info("Model comparison results not found.")
    
    st.subheader("Feature Importance")
    try:
        feature_importance = pd.read_csv('results/csv/feature_importance.csv')
        top_features = feature_importance.head(15)
        
        fig = px.bar(top_features, x='Importance', y='Feature',
                    orientation='h', title="Top 15 Most Important Features")
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.info("Feature importance data not found.")
    
    st.subheader("API Status")
    if API_AVAILABLE:
        try:
            response = requests.get(f"{API_URL}/health")
            health = response.json()
            st.json(health)
        except:
            st.error("Could not fetch API health status")
    else:
        st.warning("API is not running")

# Footer
st.markdown("---")
st.markdown("**Employee Attrition Prediction System** | Built with Streamlit & FastAPI")

