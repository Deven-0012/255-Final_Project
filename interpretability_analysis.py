"""
Model Interpretability Analysis using SHAP and LIME
Employee Attrition Prediction - Final Project
Team: Weiyu Wang, Deven Desai, Aarsh Sheth
Instructor: Prof. Gautam Krishna
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Create results directory structure
results_dir = 'results'
os.makedirs(os.path.join(results_dir, 'figures'), exist_ok=True)
os.makedirs(os.path.join(results_dir, 'csv'), exist_ok=True)
os.makedirs(os.path.join(results_dir, 'lime'), exist_ok=True)
figures_dir = os.path.join(results_dir, 'figures')
csv_dir = os.path.join(results_dir, 'csv')
lime_dir = os.path.join(results_dir, 'lime')

# SHAP and LIME imports
import shap
import lime
import lime.lime_tabular

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Set visualization parameters
plt.rcParams['figure.dpi'] = 150
plt.rcParams['figure.figsize'] = (12, 8)
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)

print("="*80)
print("MODEL INTERPRETABILITY ANALYSIS")
print("SHAP & LIME Explanations for Employee Attrition Prediction")
print("="*80)

# ============================================================================
# 1. LOAD DATA AND PREPARE MODEL
# ============================================================================
print("\n" + "="*80)
print("PHASE 1: LOADING DATA AND PREPARING MODEL")
print("="*80)

# Load dataset
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
print(f"\n✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# Data cleaning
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

print(f"✓ Features prepared: {X.shape[1]} features")

# Handle class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print(f"✓ SMOTE applied: {X_resampled.shape[0]} samples after resampling")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, 
    test_size=0.3, 
    random_state=42, 
    stratify=y_resampled
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

print(f"✓ Training set: {X_train_scaled.shape[0]} samples")
print(f"✓ Testing set: {X_test_scaled.shape[0]} samples")

# ============================================================================
# 2. TRAIN BEST MODEL (Random Forest - typically best for this task)
# ============================================================================
print("\n" + "="*80)
print("PHASE 2: TRAINING MODEL FOR INTERPRETABILITY")
print("="*80)

# Use Random Forest as it's typically the best model and SHAP works well with it
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_scaled, y_train)

# Evaluate model
y_pred = rf_model.predict(X_test_scaled)
accuracy = (y_pred == y_test).mean()
print(f"✓ Model trained successfully")
print(f"✓ Test Accuracy: {accuracy:.4f}")

# ============================================================================
# 3. SHAP ANALYSIS - GLOBAL INTERPRETABILITY
# ============================================================================
print("\n" + "="*80)
print("PHASE 3: SHAP GLOBAL INTERPRETABILITY ANALYSIS")
print("="*80)

# Create SHAP explainer
print("\nCreating SHAP TreeExplainer...")
explainer = shap.TreeExplainer(rf_model)

# Calculate SHAP values for a sample of test data (for faster computation)
print("Calculating SHAP values for test set (this may take a few minutes)...")
sample_size = min(500, len(X_test_scaled))  # Use sample for faster computation
X_test_sample = X_test_scaled.iloc[:sample_size]
shap_values = explainer.shap_values(X_test_sample)

# For binary classification, shap_values is a list [class_0, class_1]
# We'll use class_1 (attrition) for analysis
if isinstance(shap_values, list):
    shap_values_attrition = shap_values[1]
else:
    shap_values_attrition = shap_values

print(f"✓ SHAP values calculated for {sample_size} samples")

# 3.1 Summary Plot
print("\nGenerating SHAP Summary Plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values_attrition, X_test_sample, show=False, max_display=20)
plt.title('SHAP Summary Plot - Feature Importance for Attrition Prediction', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'shap_summary_plot.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'shap_summary_plot.png')}")
plt.close()

# 3.2 Bar Plot (Mean SHAP Values)
print("Generating SHAP Bar Plot...")
plt.figure(figsize=(12, 10))
shap.summary_plot(shap_values_attrition, X_test_sample, plot_type="bar", 
                  show=False, max_display=20)
plt.title('SHAP Bar Plot - Mean Feature Impact on Attrition', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'shap_bar_plot.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'shap_bar_plot.png')}")
plt.close()

# 3.3 Feature Importance DataFrame
print("Calculating feature importance from SHAP values...")
# Ensure shap_values_attrition is a 2D array and calculate mean properly
shap_abs = np.abs(shap_values_attrition)
if len(shap_abs.shape) > 1:
    mean_shap_values = shap_abs.mean(axis=0)
else:
    mean_shap_values = shap_abs

# Ensure both are 1D arrays with matching lengths
feature_names = list(X_test_sample.columns)
mean_shap_values = np.array(mean_shap_values).flatten()

# Verify shapes match
if len(feature_names) != len(mean_shap_values):
    print(f"Warning: Shape mismatch - Features: {len(feature_names)}, SHAP: {len(mean_shap_values)}")
    min_len = min(len(feature_names), len(mean_shap_values))
    feature_names = feature_names[:min_len]
    mean_shap_values = mean_shap_values[:min_len]

feature_importance_shap = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP_Value': mean_shap_values
}).sort_values('Mean_SHAP_Value', ascending=False)

print("\nTop 15 Features by SHAP Importance:")
print(feature_importance_shap.head(15).to_string(index=False))
feature_importance_shap.to_csv(os.path.join(csv_dir, 'shap_feature_importance.csv'), index=False)
print(f"✓ Saved: {os.path.join(csv_dir, 'shap_feature_importance.csv')}")

# 3.4 Waterfall Plot for a Specific Instance
print("\nGenerating SHAP Waterfall Plot for a high-risk employee...")
# Find an instance with high attrition probability
high_risk_idx = np.argmax(rf_model.predict_proba(X_test_sample)[:, 1])

# Get SHAP values for this specific instance - ensure it's 1D
shap_values_instance = shap_values_attrition[high_risk_idx]
if len(shap_values_instance.shape) > 1:
    # If it's 2D, take the first row (for binary classification, use class 1)
    shap_values_instance = shap_values_instance.flatten()[:len(X_test_sample.columns)]
else:
    shap_values_instance = shap_values_instance.flatten()

# Get base value - ensure it's a scalar float
if isinstance(explainer.expected_value, list):
    base_value = explainer.expected_value[1]
else:
    base_value = explainer.expected_value

# Convert to scalar if it's an array
if isinstance(base_value, np.ndarray):
    base_value = float(base_value.item() if base_value.size == 1 else base_value[0])
elif isinstance(base_value, (list, tuple)):
    base_value = float(base_value[0])
else:
    base_value = float(base_value)

# Create Explanation object
explanation = shap.Explanation(
    values=shap_values_instance,
    base_values=base_value,
    data=X_test_sample.iloc[high_risk_idx].values,
    feature_names=X_test_sample.columns.tolist()
)

plt.figure(figsize=(12, 8))
shap.plots.waterfall(explanation, show=False, max_display=15)
plt.title(f'SHAP Waterfall Plot - High-Risk Employee (Instance {high_risk_idx})', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'shap_waterfall_plot.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'shap_waterfall_plot.png')}")
plt.close()

# 3.5 Partial Dependence Plots for Top Features
print("\nGenerating SHAP Partial Dependence Plots for top 4 features...")
top_features = feature_importance_shap.head(4)['Feature'].tolist()
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.ravel()

for idx, feature in enumerate(top_features):
    feature_idx = list(X_test_sample.columns).index(feature)
    shap.plots.partial_dependence(
        feature_idx,
        rf_model.predict,
        X_test_sample,
        ice=False,
        model_expected_value=True,
        feature_expected_value=True,
        ax=axes[idx],
        show=False
    )
    axes[idx].set_title(f'Partial Dependence: {feature}', fontsize=12, fontweight='bold')

plt.suptitle('SHAP Partial Dependence Plots - Top 4 Features', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'shap_partial_dependence.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'shap_partial_dependence.png')}")
plt.close()

# ============================================================================
# 4. LIME ANALYSIS - LOCAL INTERPRETABILITY
# ============================================================================
print("\n" + "="*80)
print("PHASE 4: LIME LOCAL INTERPRETABILITY ANALYSIS")
print("="*80)

# Create LIME explainer
print("\nCreating LIME Tabular Explainer...")
explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    X_train_scaled.values,
    feature_names=X_train_scaled.columns.tolist(),
    class_names=['No Attrition', 'Attrition'],
    mode='classification',
    training_labels=y_train,
    discretize_continuous=True
)
print("✓ LIME explainer created")

# 4.1 Explain High-Risk Employee
print("\nGenerating LIME explanation for high-risk employee...")
high_risk_instance = X_test_scaled.iloc[high_risk_idx].values
explanation_high_risk = explainer_lime.explain_instance(
    high_risk_instance,
    rf_model.predict_proba,
    num_features=15,
    top_labels=2  # Get both labels to ensure we have the one we need
)

# Save explanation as HTML
explanation_high_risk.save_to_file(os.path.join(lime_dir, 'lime_explanation_high_risk.html'))
print(f"✓ Saved: {os.path.join(lime_dir, 'lime_explanation_high_risk.html')}")

# Create visualization - use label 1 (attrition) for high-risk
try:
    fig = explanation_high_risk.as_pyplot_figure(label=1)
    plt.title('LIME Explanation - High-Risk Employee (Likely to Leave)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'lime_high_risk_employee.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {os.path.join(figures_dir, 'lime_high_risk_employee.png')}")
    plt.close()
except (KeyError, ValueError) as e:
    # Fallback: try label 0 or use available labels
    available_labels = list(explanation_high_risk.available_labels())
    if available_labels:
        fig = explanation_high_risk.as_pyplot_figure(label=available_labels[0])
        plt.title('LIME Explanation - High-Risk Employee (Likely to Leave)', 
                  fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'lime_high_risk_employee.png'), dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {os.path.join(figures_dir, 'lime_high_risk_employee.png')}")
        plt.close()
    else:
        print(f"⚠️  Warning: Could not create LIME plot for high-risk employee: {e}")

# 4.2 Explain Low-Risk Employee
print("Generating LIME explanation for low-risk employee...")
low_risk_idx = np.argmin(rf_model.predict_proba(X_test_scaled)[:, 1])
low_risk_instance = X_test_scaled.iloc[low_risk_idx].values
explanation_low_risk = explainer_lime.explain_instance(
    low_risk_instance,
    rf_model.predict_proba,
    num_features=15,
    top_labels=2  # Get both labels to ensure we have the one we need
)

# Save explanation as HTML
explanation_low_risk.save_to_file(os.path.join(lime_dir, 'lime_explanation_low_risk.html'))
print(f"✓ Saved: {os.path.join(lime_dir, 'lime_explanation_low_risk.html')}")

# Create visualization - use label 0 (no attrition) for low-risk
try:
    fig = explanation_low_risk.as_pyplot_figure(label=0)
    plt.title('LIME Explanation - Low-Risk Employee (Likely to Stay)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'lime_low_risk_employee.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {os.path.join(figures_dir, 'lime_low_risk_employee.png')}")
    plt.close()
except (KeyError, ValueError) as e:
    # Fallback: try label 1 or use available labels
    available_labels = list(explanation_low_risk.available_labels())
    if available_labels:
        fig = explanation_low_risk.as_pyplot_figure(label=available_labels[0])
        plt.title('LIME Explanation - Low-Risk Employee (Likely to Stay)', 
                  fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'lime_low_risk_employee.png'), dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {os.path.join(figures_dir, 'lime_low_risk_employee.png')}")
        plt.close()
    else:
        print(f"⚠️  Warning: Could not create LIME plot for low-risk employee: {e}")

# 4.3 Explain Multiple Instances
print("\nGenerating LIME explanations for multiple instances...")
num_explanations = 5
fig, axes = plt.subplots(num_explanations, 1, figsize=(14, 4*num_explanations))

# Select diverse instances
indices = np.linspace(0, len(X_test_scaled)-1, num_explanations, dtype=int)

for idx, test_idx in enumerate(indices):
    instance = X_test_scaled.iloc[test_idx].values
    explanation = explainer_lime.explain_instance(
        instance,
        rf_model.predict_proba,
        num_features=10,
        top_labels=2  # Get both labels
    )
    
    # Create subplot - use the first available label
    available_labels = list(explanation.available_labels())
    label_to_use = available_labels[0] if available_labels else 0
    exp_list = explanation.as_list(label=label_to_use)
    features = [x[0] for x in exp_list]
    values = [x[1] for x in exp_list]
    
    colors = ['red' if v < 0 else 'green' for v in values]
    axes[idx].barh(features, values, color=colors, alpha=0.7)
    axes[idx].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    axes[idx].set_title(f'Instance {test_idx} - Predicted Probability: '
                       f'{rf_model.predict_proba(X_test_scaled.iloc[test_idx:test_idx+1])[0][1]:.3f}',
                       fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Feature Contribution', fontsize=10)
    axes[idx].grid(axis='x', alpha=0.3)

plt.suptitle('LIME Explanations - Multiple Employee Instances', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'lime_multiple_instances.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'lime_multiple_instances.png')}")
plt.close()

# ============================================================================
# 5. COMPARATIVE ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("PHASE 5: COMPARATIVE INTERPRETABILITY ANALYSIS")
print("="*80)

# Compare SHAP and LIME feature importance
print("\nComparing SHAP and LIME feature importance...")

# Get LIME feature importance (average across multiple explanations)
lime_importance = {}
num_samples = 50
for i in range(min(num_samples, len(X_test_scaled))):
    instance = X_test_scaled.iloc[i].values
    explanation = explainer_lime.explain_instance(
        instance,
        rf_model.predict_proba,
        num_features=len(X_test_scaled.columns),
        top_labels=2  # Get both labels
    )
    # Use the first available label (or label 1 for attrition)
    available_labels = list(explanation.available_labels())
    label_to_use = 1 if 1 in available_labels else (available_labels[0] if available_labels else 0)
    exp_list = explanation.as_list(label=label_to_use)
    for feature, value in exp_list:
        if feature not in lime_importance:
            lime_importance[feature] = []
        lime_importance[feature].append(abs(value))

# Calculate mean LIME importance
lime_importance_mean = {k: np.mean(v) for k, v in lime_importance.items()}
lime_df = pd.DataFrame({
    'Feature': list(lime_importance_mean.keys()),
    'Mean_LIME_Value': list(lime_importance_mean.values())
}).sort_values('Mean_LIME_Value', ascending=False)

# Merge SHAP and LIME
comparison_df = feature_importance_shap.merge(
    lime_df, 
    on='Feature', 
    how='outer'
).fillna(0).sort_values('Mean_SHAP_Value', ascending=False)

comparison_df['Rank_SHAP'] = comparison_df['Mean_SHAP_Value'].rank(ascending=False)
comparison_df['Rank_LIME'] = comparison_df['Mean_LIME_Value'].rank(ascending=False)

print("\nTop 15 Features - SHAP vs LIME Comparison:")
print(comparison_df.head(15)[['Feature', 'Mean_SHAP_Value', 'Mean_LIME_Value', 
                              'Rank_SHAP', 'Rank_LIME']].to_string(index=False))

comparison_df.to_csv(os.path.join(csv_dir, 'shap_lime_comparison.csv'), index=False)
print(f"✓ Saved: {os.path.join(csv_dir, 'shap_lime_comparison.csv')}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 10))

# SHAP Top Features
top_shap = comparison_df.head(15)
axes[0].barh(range(len(top_shap)), top_shap['Mean_SHAP_Value'], color='steelblue')
axes[0].set_yticks(range(len(top_shap)))
axes[0].set_yticklabels(top_shap['Feature'], fontsize=9)
axes[0].set_xlabel('Mean SHAP Value', fontsize=12)
axes[0].set_title('Top 15 Features - SHAP Importance', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(axis='x', alpha=0.3)

# LIME Top Features
top_lime = comparison_df.nlargest(15, 'Mean_LIME_Value')
axes[1].barh(range(len(top_lime)), top_lime['Mean_LIME_Value'], color='coral')
axes[1].set_yticks(range(len(top_lime)))
axes[1].set_yticklabels(top_lime['Feature'], fontsize=9)
axes[1].set_xlabel('Mean LIME Value', fontsize=12)
axes[1].set_title('Top 15 Features - LIME Importance', fontsize=14, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(axis='x', alpha=0.3)

plt.suptitle('SHAP vs LIME Feature Importance Comparison', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'shap_lime_comparison.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'shap_lime_comparison.png')}")
plt.close()

# ============================================================================
# 6. ACTIONABLE INSIGHTS
# ============================================================================
print("\n" + "="*80)
print("PHASE 6: GENERATING ACTIONABLE INSIGHTS")
print("="*80)

print("\n" + "="*80)
print("KEY FINDINGS FROM INTERPRETABILITY ANALYSIS")
print("="*80)

print("\n📊 TOP FACTORS INFLUENCING EMPLOYEE ATTRITION:")
print("-" * 80)
for idx, row in feature_importance_shap.head(10).iterrows():
    print(f"{idx+1:2d}. {row['Feature']:30s} (SHAP Value: {row['Mean_SHAP_Value']:.4f})")

print("\n💡 RECOMMENDATIONS FOR HR:")
print("-" * 80)
print("1. Monitor employees with low job satisfaction and work-life balance")
print("2. Pay attention to employees working overtime frequently")
print("3. Review compensation for employees with high experience but low income")
print("4. Focus retention efforts on employees in their first 2-3 years")
print("5. Improve promotion opportunities and career development paths")
print("6. Enhance manager-employee relationships and communication")

print("\n" + "="*80)
print("INTERPRETABILITY ANALYSIS COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\nGenerated Files in {results_dir}/:")
print(f"  Figures ({figures_dir}/):")
print("    ✓ shap_summary_plot.png")
print("    ✓ shap_bar_plot.png")
print("    ✓ shap_waterfall_plot.png")
print("    ✓ shap_partial_dependence.png")
print("    ✓ lime_high_risk_employee.png")
print("    ✓ lime_low_risk_employee.png")
print("    ✓ lime_multiple_instances.png")
print("    ✓ shap_lime_comparison.png")
print(f"  CSV Files ({csv_dir}/):")
print("    ✓ shap_feature_importance.csv")
print("    ✓ shap_lime_comparison.csv")
print(f"  LIME HTML ({lime_dir}/):")
print("    ✓ lime_explanation_high_risk.html")
print("    ✓ lime_explanation_low_risk.html")
print("="*80)

