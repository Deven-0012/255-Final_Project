"""
Employee Attrition Prediction using Machine Learning
Data Mining - Final Project
Team: Weiyu Wang, Deven Desai, Aarsh Sheth
Instructor: Prof. Gautam Krishna
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                             roc_curve, accuracy_score, precision_score, recall_score, 
                             f1_score, precision_recall_curve, auc)
from imblearn.over_sampling import SMOTE
import shap
import lime
import lime.lime_tabular
import os
import warnings
warnings.filterwarnings('ignore')

# Set visualization parameters
plt.rcParams['figure.dpi'] = 150
plt.rcParams['figure.figsize'] = (10, 6)
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)

print("="*80)
print("EMPLOYEE ATTRITION PREDICTION PROJECT")
print("="*80)

# ============================================================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================
print("\n" + "="*80)
print("PHASE 1: DATA LOADING AND EXPLORATION")
print("="*80)

df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\n" + "-"*80)
print("First 5 rows:")
print(df.head())

print("\n" + "-"*80)
print("Dataset Information:")
print(df.info())

print("\n" + "-"*80)
print("Missing Values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values found!")
else:
    print(missing[missing > 0])

print("\n" + "-"*80)
print("Duplicate Rows:")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")

# ============================================================================
# 2. DATA CLEANING AND PREPROCESSING
# ============================================================================
print("\n" + "="*80)
print("PHASE 2: DATA CLEANING AND PREPROCESSING")
print("="*80)

# Drop unnecessary columns
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
print(f"\nDropping unnecessary columns: {columns_to_drop}")
df_clean = df.drop(columns_to_drop, axis=1)

# Remove duplicates
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"✓ Dataset shape after cleaning: {df_clean.shape}")

# ============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*80)
print("PHASE 3: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Numerical statistics
print("\nNumerical Variable Statistics:")
print(df_clean.describe().round(2))

# Target variable analysis
print("\n" + "-"*80)
print("Target Variable (Attrition) Distribution:")
attrition_counts = df_clean['Attrition'].value_counts()
attrition_percentages = df_clean['Attrition'].value_counts(normalize=True) * 100
attrition_df = pd.DataFrame({
    'Count': attrition_counts,
    'Percentage': attrition_percentages.round(2)
})
print(attrition_df)

# Categorical variable analysis
categorical_cols = df_clean.select_dtypes(include=['object']).columns
print(f"\n✓ Identified {len(categorical_cols)} categorical variables: {list(categorical_cols)}")

# Numerical variable analysis
numerical_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns
print(f"✓ Identified {len(numerical_cols)} numerical variables")

# ============================================================================
# 4. FEATURE ENGINEERING
# ============================================================================
print("\n" + "="*80)
print("PHASE 4: FEATURE ENGINEERING")
print("="*80)

# Create new features
print("\nCreating engineered features:")

# 1. Ratio of tenure to age
df_clean['TenureToAgeRatio'] = df_clean['YearsAtCompany'] / df_clean['Age']
print("✓ Created TenureToAgeRatio: YearsAtCompany / Age")

# 2. Promotion interval
df_clean['PromotionInterval'] = df_clean['YearsSinceLastPromotion'] / (df_clean['YearsAtCompany'] + 1)
print("✓ Created PromotionInterval: YearsSinceLastPromotion / (YearsAtCompany + 1)")

# 3. Income to experience ratio
df_clean['IncomeToExperienceRatio'] = df_clean['MonthlyIncome'] / (df_clean['TotalWorkingYears'] + 1)
print("✓ Created IncomeToExperienceRatio: MonthlyIncome / (TotalWorkingYears + 1)")

# 4. Satisfaction score (average of satisfaction metrics)
satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction', 'WorkLifeBalance']
df_clean['AvgSatisfaction'] = df_clean[satisfaction_cols].mean(axis=1)
print("✓ Created AvgSatisfaction: Average of all satisfaction metrics")

# 5. Years since last working relationship change
df_clean['StabilityScore'] = df_clean['YearsAtCompany'] - df_clean['YearsWithCurrManager']
print("✓ Created StabilityScore: YearsAtCompany - YearsWithCurrManager")

print(f"\n✓ Total features after engineering: {df_clean.shape[1]}")

# ============================================================================
# 5. ENCODING AND FEATURE PREPARATION
# ============================================================================
print("\n" + "="*80)
print("PHASE 5: ENCODING AND FEATURE PREPARATION")
print("="*80)

# Encode target variable
print("\nEncoding target variable (Attrition)...")
label_encoder = LabelEncoder()
df_clean['Attrition'] = label_encoder.fit_transform(df_clean['Attrition'])
print(f"✓ Attrition encoded: No=0, Yes=1")

# One-hot encoding for categorical variables
categorical_features = [
    'BusinessTravel', 'Department', 'EducationField', 
    'Gender', 'JobRole', 'MaritalStatus', 'OverTime'
]

print(f"\nApplying one-hot encoding to {len(categorical_features)} categorical features...")
df_encoded = pd.get_dummies(df_clean, columns=categorical_features, drop_first=True)
print(f"✓ Shape after encoding: {df_encoded.shape}")

# ============================================================================
# 6. FEATURE SELECTION
# ============================================================================
print("\n" + "="*80)
print("PHASE 6: FEATURE SELECTION")
print("="*80)

# Separate features and target
X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"Number of features: {X.shape[1]}")

# Feature importance using Random Forest
print("\nCalculating feature importance...")
rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
rf_temp.fit(X, y)
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_temp.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))

# ============================================================================
# 7. HANDLING CLASS IMBALANCE
# ============================================================================
print("\n" + "="*80)
print("PHASE 7: HANDLING CLASS IMBALANCE")
print("="*80)

print("\nOriginal class distribution:")
print(f"No Attrition (0): {(y == 0).sum()} ({(y == 0).sum() / len(y) * 100:.2f}%)")
print(f"Attrition (1): {(y == 1).sum()} ({(y == 1).sum() / len(y) * 100:.2f}%)")
print(f"Imbalance ratio: {(y == 0).sum() / (y == 1).sum():.2f}:1")

# Apply SMOTE
print("\nApplying SMOTE (Synthetic Minority Over-sampling Technique)...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("\nResampled class distribution:")
print(f"No Attrition (0): {(y_resampled == 0).sum()} ({(y_resampled == 0).sum() / len(y_resampled) * 100:.2f}%)")
print(f"Attrition (1): {(y_resampled == 1).sum()} ({(y_resampled == 1).sum() / len(y_resampled) * 100:.2f}%)")
print(f"✓ Classes are now balanced!")

# ============================================================================
# 8. TRAIN-TEST SPLIT
# ============================================================================
print("\n" + "="*80)
print("PHASE 8: TRAIN-TEST SPLIT")
print("="*80)

# Split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, 
    test_size=0.3, 
    random_state=42, 
    stratify=y_resampled
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"Split ratio: 70% train, 30% test")

# ============================================================================
# 9. FEATURE SCALING
# ============================================================================
print("\n" + "="*80)
print("PHASE 9: FEATURE SCALING")
print("="*80)

print("\nApplying StandardScaler to features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for interpretability
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

print(f"✓ Features scaled with mean=0 and std=1")
print(f"✓ Training set scaled shape: {X_train_scaled.shape}")
print(f"✓ Testing set scaled shape: {X_test_scaled.shape}")

# ============================================================================
# 10. MODEL TRAINING AND EVALUATION
# ============================================================================
print("\n" + "="*80)
print("PHASE 10: MODEL TRAINING AND HYPERPARAMETER TUNING")
print("="*80)

# Define models with hyperparameter grids
models = {
    'Logistic Regression': {
        'model': LogisticRegression(random_state=42, max_iter=1000),
        'params': {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }
    },
    'Decision Tree': {
        'model': DecisionTreeClassifier(random_state=42),
        'params': {
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
    },
    'Random Forest': {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
    },
    'K-Nearest Neighbors': {
        'model': KNeighborsClassifier(),
        'params': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
    },
    'Support Vector Machine': {
        'model': SVC(random_state=42, probability=True),
        'params': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        }
    }
}

# Train and tune models
trained_models = {}
results = []

for name, config in models.items():
    print(f"\n{'-'*80}")
    print(f"Training {name}...")
    print(f"{'-'*80}")
    
    # GridSearchCV with cross-validation
    grid_search = GridSearchCV(
        config['model'],
        config['params'],
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )
    
    # Train
    grid_search.fit(X_train_scaled, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    trained_models[name] = best_model
    
    print(f"✓ Best parameters: {grid_search.best_params_}")
    print(f"✓ Best CV ROC-AUC Score: {grid_search.best_score_:.4f}")
    
    # Predictions
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\nTest Set Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })

# ============================================================================
# 11. RESULTS COMPARISON
# ============================================================================
print("\n" + "="*80)
print("PHASE 11: MODEL COMPARISON")
print("="*80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('ROC-AUC', ascending=False)

print("\nModel Performance Comparison:")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]['Model']
print(f"\n{'🏆 '*20}")
print(f"BEST MODEL: {best_model_name}")
print(f"ROC-AUC Score: {results_df.iloc[0]['ROC-AUC']:.4f}")
print(f"{'🏆 '*20}")

# ============================================================================
# 12. DETAILED ANALYSIS OF BEST MODEL
# ============================================================================
print("\n" + "="*80)
print("PHASE 12: DETAILED ANALYSIS OF BEST MODEL")
print("="*80)

best_model = trained_models[best_model_name]
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

print(f"\nDetailed Classification Report for {best_model_name}:")
print(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"\nTrue Negatives:  {cm[0,0]}")
print(f"False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}")
print(f"True Positives:  {cm[1,1]}")

# ============================================================================
# 13. SAVE RESULTS AND MODEL ARTIFACTS
# ============================================================================
print("\n" + "="*80)
print("PHASE 13: SAVING RESULTS")
print("="*80)

# Create results directory if it doesn't exist
import os
results_dir = 'results'
os.makedirs(results_dir, exist_ok=True)
os.makedirs(os.path.join(results_dir, 'csv'), exist_ok=True)

# Create models directory for API
models_dir = 'api/models'
os.makedirs(models_dir, exist_ok=True)

# Save comparison results
results_path = os.path.join(results_dir, 'csv', 'model_comparison_results.csv')
results_df.to_csv(results_path, index=False)
print(f"✓ Saved: {results_path}")

# Save feature importance
feature_importance_path = os.path.join(results_dir, 'csv', 'feature_importance.csv')
feature_importance.to_csv(feature_importance_path, index=False)
print(f"✓ Saved: {feature_importance_path}")

# Save predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred,
    'Probability': y_pred_proba
})
predictions_path = os.path.join(results_dir, 'csv', 'test_predictions.csv')
predictions_df.to_csv(predictions_path, index=False)
print(f"✓ Saved: {predictions_path}")

# Save model artifacts for API
print("\n" + "-"*80)
print("Saving model artifacts for API deployment...")
import pickle

# Save best model
model_path = os.path.join(models_dir, 'best_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Saved: {model_path}")

# Save scaler
scaler_path = os.path.join(models_dir, 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Saved: {scaler_path}")

# Save label encoder
label_encoder_path = os.path.join(models_dir, 'label_encoder.pkl')
with open(label_encoder_path, 'wb') as f:
    pickle.dump(label_encoder, f)
print(f"✓ Saved: {label_encoder_path}")

# Save feature names
feature_names_path = os.path.join(models_dir, 'feature_names.pkl')
with open(feature_names_path, 'wb') as f:
    pickle.dump(list(X_train_scaled.columns), f)
print(f"✓ Saved: {feature_names_path}")

# Optional: MLflow logging
try:
    from mlflow_tracking import log_best_model
    print("\n" + "-"*80)
    print("Logging model to MLflow...")
    
    best_metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    }
    
    best_params = {
        'model_type': best_model_name,
        'n_features': X_train_scaled.shape[1]
    }
    
    log_best_model(best_model, best_metrics, best_params)
    print("✓ Model logged to MLflow")
except ImportError:
    print("⚠️  MLflow not available. Install with: pip install mlflow")
except Exception as e:
    print(f"⚠️  MLflow logging failed: {e}")

print("\n" + "="*80)
print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nNext steps:")
print("1. Run visualization_script.py for detailed visualizations")
print("2. Run interpretability_analysis.py for SHAP and LIME analysis")
print("3. Review generated CSV files for detailed results")
print("\n🚀 Deployment Options:")
print("4. Start API: python api/app.py")
print("5. Start Dashboard: streamlit run dashboard/app.py")
print("6. View MLflow UI: mlflow ui")
print("="*80)