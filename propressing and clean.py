import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import os
import warnings
warnings.filterwarnings('ignore')

# Create results directory structure
results_dir = 'results'
os.makedirs(results_dir, exist_ok=True)
os.makedirs(os.path.join(results_dir, 'figures'), exist_ok=True)
figures_dir = os.path.join(results_dir, 'figures')

plt.rcParams['figure.dpi'] = 200
sns.set_theme(style='white', font_scale=1)

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

print("\nDataset shape:", df.shape)
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset info:")
df.info()

# ----------------------------
# Check missing values
# ----------------------------
print("\nMissing values:")
print(df.isnull().sum())

# ----------------------------
# Drop unnecessary columns
# ----------------------------
df_clean = df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1)

# ----------------------------
# Remove duplicates
# ----------------------------
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print("\nDataset shape after removing duplicates:", df_clean.shape)

# ----------------------------
# Create Excel file for statistics
# ----------------------------
output_path = os.path.join(results_dir, 'output.xlsx')
writer = pd.ExcelWriter(output_path)

print("\nDescriptive statistics for numerical variables:")
desc = df_clean.describe().round(2)
print(desc)
desc.to_excel(writer, sheet_name='Numerical_Statistics')

print("\nCategorical variable statistics:")
vc = pd.DataFrame()
ct = pd.DataFrame()

categorical_cols = df_clean.select_dtypes(include=['object']).columns

for col in categorical_cols:
    # Value counts
    t = pd.DataFrame(df_clean[col].value_counts())
    t['percent'] = (t[col] / df_clean.shape[0]).round(2)
    t = t.reset_index()
    vc = pd.concat([vc, pd.DataFrame([t.columns]), pd.DataFrame(t.values)])
    print(vc)

    # Crosstab (Attrition relationship)
    t = pd.crosstab(df_clean[col], df_clean['Attrition'], normalize='index')
    t.columns = ['Attrition_No', 'Attrition_Yes']
    t = t.round(2).reset_index()

    # Barplot
    t.set_index(col).plot.bar(ylabel='Attrition Rate')
    rotation = 60 if col == 'EducationField' else 90 if col == 'JobRole' else 0
    plt.xticks(rotation=rotation)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f'Attrition_Rate_by_{col}.png'))

    # Save crosstab to sheet
    ct = pd.concat([ct, pd.DataFrame([t.columns]), pd.DataFrame(t.values)])
    print(ct)

vc.to_excel(writer, sheet_name='Categorical_Statistics', index=False, header=False)
ct.to_excel(writer, sheet_name='Crosstab_Results', index=False, header=False)

# Save Excel
writer.close()
print(f"\n✓ Saved Excel file: {output_path}")

# ----------------------------
# Encode Target Variable (Attrition)
# ----------------------------
label_encoder = LabelEncoder()
df_clean['Attrition'] = label_encoder.fit_transform(df_clean['Attrition'])

# ----------------------------
# One-hot encoding for categorical variables
# ----------------------------
categorical_features = [
    'BusinessTravel', 'Department', 'EducationField', 
    'Gender', 'JobRole', 'MaritalStatus', 'OverTime'
]

df_encoded = pd.get_dummies(df_clean, columns=categorical_features, drop_first=True)

print(f"\nShape after encoding: {df_encoded.shape}")

# ----------------------------
# Split features and target
# ----------------------------
X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

# ----------------------------
# Check class imbalance
# ----------------------------
print("\nAttrition class distribution:")
print(y.value_counts())
print(f"Attrition rate: {y.mean():.2%}")

# ----------------------------
# Handle class imbalance (SMOTE)
# ----------------------------
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("\nResampled class distribution:")
print(pd.Series(y_resampled).value_counts())

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# ----------------------------
# Feature scaling
# ----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")