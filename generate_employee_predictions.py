"""
Generate Detailed Employee Predictions File
Creates a comprehensive file with predictions for all employees including their details
"""

import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

print("="*80)
print("GENERATING DETAILED EMPLOYEE PREDICTIONS")
print("="*80)

# ============================================================================
# 1. LOAD DATA AND PREPARE
# ============================================================================
print("\n1. Loading and preparing data...")

# Load original dataset
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
print(f"✓ Loaded dataset: {df.shape[0]} employees")

# Keep original employee data for reference
employee_info = df[['EmployeeNumber', 'Age', 'Gender', 'Department', 'JobRole', 
                    'MaritalStatus', 'Education', 'EducationField', 'MonthlyIncome',
                    'YearsAtCompany', 'TotalWorkingYears', 'JobSatisfaction',
                    'EnvironmentSatisfaction', 'WorkLifeBalance', 'OverTime',
                    'BusinessTravel', 'Attrition']].copy()

# Data cleaning (same as main script)
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df_clean = df.drop(columns_to_drop, axis=1)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)

# Feature engineering
df_clean['TenureToAgeRatio'] = df_clean['YearsAtCompany'] / df_clean['Age']
df_clean['PromotionInterval'] = df_clean['YearsSinceLastPromotion'] / (df_clean['YearsAtCompany'] + 1)
df_clean['IncomeToExperienceRatio'] = df_clean['MonthlyIncome'] / (df_clean['TotalWorkingYears'] + 1)
satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction', 'WorkLifeBalance']
df_clean['AvgSatisfaction'] = df_clean[satisfaction_cols].mean(axis=1)
df_clean['StabilityScore'] = df_clean['YearsAtCompany'] - df_clean['YearsWithCurrManager']

# Encode target variable
label_encoder = LabelEncoder()
df_clean['Attrition'] = label_encoder.fit_transform(df_clean['Attrition'])

# One-hot encoding
categorical_features = [
    'BusinessTravel', 'Department', 'EducationField', 
    'Gender', 'JobRole', 'MaritalStatus', 'OverTime'
]
df_encoded = pd.get_dummies(df_clean, columns=categorical_features, drop_first=True)

# Separate features and target
X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

print(f"✓ Prepared {X.shape[1]} features")

# ============================================================================
# 2. TRAIN MODEL (Same as main script)
# ============================================================================
print("\n2. Training Random Forest model...")

# Handle class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)
X_scaled = pd.DataFrame(X_scaled, columns=X_resampled.columns)

# Train Random Forest (best model)
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_scaled, y_resampled)
print("✓ Model trained")

# ============================================================================
# 3. MAKE PREDICTIONS ON ALL ORIGINAL EMPLOYEES
# ============================================================================
print("\n3. Making predictions on all employees...")

# Scale original data
X_original_scaled = scaler.transform(X)
X_original_scaled = pd.DataFrame(X_original_scaled, columns=X.columns)

# Make predictions
predictions = rf_model.predict(X_original_scaled)
prediction_proba = rf_model.predict_proba(X_original_scaled)[:, 1]

print(f"✓ Predictions generated for {len(predictions)} employees")

# ============================================================================
# 4. CREATE DETAILED PREDICTION FILE
# ============================================================================
print("\n4. Creating detailed prediction file...")

# Create comprehensive prediction dataframe
detailed_predictions = employee_info.copy()

# Add predictions
detailed_predictions['Predicted_Attrition'] = predictions
detailed_predictions['Attrition_Probability'] = prediction_proba
detailed_predictions['Prediction_Status'] = detailed_predictions['Predicted_Attrition'].map({0: 'Likely to Stay', 1: 'Likely to Leave'})
detailed_predictions['Risk_Level'] = pd.cut(
    detailed_predictions['Attrition_Probability'],
    bins=[0, 0.3, 0.7, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)

# Add actual vs predicted comparison (convert Attrition to numeric first)
actual_attrition_numeric = label_encoder.transform(employee_info['Attrition'])
detailed_predictions['Actual_Attrition_Numeric'] = actual_attrition_numeric
detailed_predictions['Correct_Prediction'] = (detailed_predictions['Actual_Attrition_Numeric'] == detailed_predictions['Predicted_Attrition'])

# Sort by risk (highest probability first)
detailed_predictions = detailed_predictions.sort_values('Attrition_Probability', ascending=False).reset_index(drop=True)

# Reorder columns for better readability
column_order = [
    'EmployeeNumber', 'Prediction_Status', 'Risk_Level', 'Attrition_Probability',
    'Predicted_Attrition', 'Actual_Attrition_Numeric', 'Attrition', 'Correct_Prediction',
    'Age', 'Gender', 'Department', 'JobRole', 'MaritalStatus',
    'MonthlyIncome', 'YearsAtCompany', 'TotalWorkingYears',
    'JobSatisfaction', 'EnvironmentSatisfaction', 'WorkLifeBalance',
    'OverTime', 'BusinessTravel', 'Education', 'EducationField'
]

# Select only columns that exist
available_columns = [col for col in column_order if col in detailed_predictions.columns]
# Add any remaining columns that weren't in the order
remaining_cols = [col for col in detailed_predictions.columns if col not in available_columns]
detailed_predictions = detailed_predictions[available_columns + remaining_cols]

# ============================================================================
# 5. SAVE RESULTS
# ============================================================================
print("\n5. Saving results...")

# Create results directory
results_dir = 'results'
os.makedirs(os.path.join(results_dir, 'csv'), exist_ok=True)

# Save detailed predictions
output_path = os.path.join(results_dir, 'csv', 'employee_predictions_detailed.csv')
detailed_predictions.to_csv(output_path, index=False)
print(f"✓ Saved: {output_path}")

# Create summary statistics
summary_stats = {
    'Total_Employees': len(detailed_predictions),
    'Predicted_to_Leave': (detailed_predictions['Predicted_Attrition'] == 1).sum(),
    'Predicted_to_Stay': (detailed_predictions['Predicted_Attrition'] == 0).sum(),
    'High_Risk_Count': (detailed_predictions['Risk_Level'] == 'High Risk').sum(),
    'Medium_Risk_Count': (detailed_predictions['Risk_Level'] == 'Medium Risk').sum(),
    'Low_Risk_Count': (detailed_predictions['Risk_Level'] == 'Low Risk').sum(),
    'Actual_Left': (detailed_predictions['Actual_Attrition_Numeric'] == 1).sum() if 'Actual_Attrition_Numeric' in detailed_predictions.columns else 'N/A',
    'Actual_Stayed': (detailed_predictions['Actual_Attrition_Numeric'] == 0).sum() if 'Actual_Attrition_Numeric' in detailed_predictions.columns else 'N/A',
}

summary_df = pd.DataFrame([summary_stats])
summary_path = os.path.join(results_dir, 'csv', 'prediction_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"✓ Saved: {summary_path}")

# Create high-risk employees list
high_risk_employees = detailed_predictions[detailed_predictions['Risk_Level'] == 'High Risk'].copy()
if len(high_risk_employees) > 0:
    high_risk_path = os.path.join(results_dir, 'csv', 'high_risk_employees.csv')
    high_risk_employees.to_csv(high_risk_path, index=False)
    print(f"✓ Saved: {high_risk_path} ({len(high_risk_employees)} employees)")

# ============================================================================
# 6. PRINT SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PREDICTION SUMMARY")
print("="*80)
print(f"\nTotal Employees Analyzed: {summary_stats['Total_Employees']}")
print(f"\nPredictions:")
print(f"  • Likely to Leave: {summary_stats['Predicted_to_Leave']} ({summary_stats['Predicted_to_Leave']/summary_stats['Total_Employees']*100:.1f}%)")
print(f"  • Likely to Stay: {summary_stats['Predicted_to_Stay']} ({summary_stats['Predicted_to_Stay']/summary_stats['Total_Employees']*100:.1f}%)")
print(f"\nRisk Levels:")
print(f"  • High Risk: {summary_stats['High_Risk_Count']} employees")
print(f"  • Medium Risk: {summary_stats['Medium_Risk_Count']} employees")
print(f"  • Low Risk: {summary_stats['Low_Risk_Count']} employees")

if 'Actual_Attrition_Numeric' in detailed_predictions.columns:
    print(f"\nActual Attrition (for comparison):")
    print(f"  • Left: {summary_stats['Actual_Left']} employees")
    print(f"  • Stayed: {summary_stats['Actual_Stayed']} employees")

print("\n" + "="*80)
print("DETAILED PREDICTION FILE CREATED SUCCESSFULLY!")
print("="*80)
print(f"\nMain File: {output_path}")
print("\nThis file contains:")
print("  • Employee numbers and identifiers")
print("  • Prediction status (Likely to Leave/Stay)")
print("  • Risk level (High/Medium/Low)")
print("  • Attrition probability (0-1)")
print("  • Employee demographics and job details")
print("  • Actual vs predicted comparison")
print("="*80)

