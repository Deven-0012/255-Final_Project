"""
Advanced Visualization Script for Employee Attrition Prediction
Generates publication-quality figures for the final report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from imblearn.over_sampling import SMOTE
import os
import warnings
warnings.filterwarnings('ignore')

# Create results directory structure
results_dir = 'results'
os.makedirs(os.path.join(results_dir, 'figures'), exist_ok=True)
figures_dir = os.path.join(results_dir, 'figures')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("GENERATING COMPREHENSIVE VISUALIZATIONS")
print("="*80)

# Load and prepare data
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
df_clean = df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1)

# ============================================================================
# 1. DISTRIBUTION ANALYSIS
# ============================================================================
print("\n1. Creating distribution visualizations...")

# Target distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count plot
sns.countplot(data=df_clean, x='Attrition', ax=axes[0], palette='Set2')
axes[0].set_title('Attrition Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Attrition Status', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
for container in axes[0].containers:
    axes[0].bar_label(container)

# Pie chart
attrition_counts = df_clean['Attrition'].value_counts()
axes[1].pie(attrition_counts, labels=attrition_counts.index, autopct='%1.1f%%',
            startangle=90, colors=['#90EE90', '#FFB6C1'])
axes[1].set_title('Attrition Percentage Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig1_attrition_distribution.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig1_attrition_distribution.png')}")
plt.close()

# ============================================================================
# 2. DEMOGRAPHIC ANALYSIS
# ============================================================================
print("2. Creating demographic analysis visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

categorical_vars = ['Department', 'Gender', 'MaritalStatus', 'EducationField', 'JobRole', 'BusinessTravel']

for idx, var in enumerate(categorical_vars[:6]):
    if var == 'JobRole':
        plt.sca(axes[idx])
        df_temp = df_clean[var].value_counts().head(10)
        sns.barplot(x=df_temp.values, y=df_temp.index, ax=axes[idx], palette='viridis')
        axes[idx].set_title(f'Top 10 {var}', fontsize=12, fontweight='bold')
    else:
        sns.countplot(data=df_clean, y=var if var=='JobRole' else None, x=None if var=='JobRole' else var,
                     ax=axes[idx], palette='Set3')
        axes[idx].set_title(f'{var} Distribution', fontsize=12, fontweight='bold')
        if var != 'JobRole':
            plt.sca(axes[idx])
            plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig2_demographic_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig2_demographic_analysis.png')}")
plt.close()

# ============================================================================
# 3. ATTRITION BY CATEGORIES
# ============================================================================
print("3. Creating attrition rate by category visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for idx, var in enumerate(['OverTime', 'Department', 'BusinessTravel', 'JobRole', 'MaritalStatus', 'Gender']):
    if var == 'JobRole':
        data = pd.crosstab(df_clean[var], df_clean['Attrition'], normalize='index') * 100
        data = data.sort_values(by='Yes', ascending=False).head(10)
        data['Yes'].plot(kind='barh', ax=axes[idx], color='coral')
        axes[idx].set_title(f'Attrition Rate by {var} (Top 10)', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Attrition Rate (%)')
    else:
        data = pd.crosstab(df_clean[var], df_clean['Attrition'], normalize='index') * 100
        data.plot(kind='bar', ax=axes[idx], color=['lightblue', 'coral'])
        axes[idx].set_title(f'Attrition Rate by {var}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Percentage (%)')
        axes[idx].legend(['No Attrition', 'Attrition'])
        axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig3_attrition_by_categories.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig3_attrition_by_categories.png')}")
plt.close()

# ============================================================================
# 4. NUMERICAL FEATURES ANALYSIS
# ============================================================================
print("4. Creating numerical features analysis...")

numerical_features = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'TotalWorkingYears', 
                      'YearsSinceLastPromotion', 'YearsWithCurrManager']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for idx, feature in enumerate(numerical_features):
    df_clean.boxplot(column=feature, by='Attrition', ax=axes[idx])
    axes[idx].set_title(f'{feature} vs Attrition', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Attrition')
    axes[idx].set_ylabel(feature)
    plt.sca(axes[idx])
    plt.suptitle('')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig4_numerical_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig4_numerical_analysis.png')}")
plt.close()

# ============================================================================
# 5. CORRELATION HEATMAP
# ============================================================================
print("5. Creating correlation heatmap...")

# Encode target for correlation
df_corr = df_clean.copy()
df_corr['Attrition'] = LabelEncoder().fit_transform(df_corr['Attrition'])

# Select numerical columns
numerical_cols = df_corr.select_dtypes(include=[np.number]).columns
corr_matrix = df_corr[numerical_cols].corr()

# Plot
fig, ax = plt.subplots(figsize=(16, 14))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            ax=ax)
ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig5_correlation_heatmap.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig5_correlation_heatmap.png')}")
plt.close()

# ============================================================================
# 6. SATISFACTION SCORES ANALYSIS
# ============================================================================
print("6. Creating satisfaction analysis...")

satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 
                     'RelationshipSatisfaction', 'WorkLifeBalance']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for idx, col in enumerate(satisfaction_cols):
    df_sat = df_clean.groupby([col, 'Attrition']).size().unstack(fill_value=0)
    df_sat_pct = df_sat.div(df_sat.sum(axis=1), axis=0) * 100
    
    df_sat_pct.plot(kind='bar', stacked=True, ax=axes[idx], color=['lightblue', 'coral'])
    axes[idx].set_title(f'{col} vs Attrition', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Percentage (%)')
    axes[idx].legend(['No Attrition', 'Attrition'])
    axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig6_satisfaction_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig6_satisfaction_analysis.png')}")
plt.close()

# ============================================================================
# 7. MODEL PERFORMANCE COMPARISON
# ============================================================================
print("7. Creating model performance comparison...")

# Load results
results_df = pd.read_csv(os.path.join(results_dir, 'csv', 'model_comparison_results.csv'))

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Accuracy comparison
ax = axes[0, 0]
bars = ax.barh(results_df['Model'], results_df['Accuracy'], color='skyblue')
ax.set_xlabel('Accuracy', fontsize=12)
ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax.set_xlim([0.7, 1.0])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
            ha='left', va='center', fontweight='bold')

# Precision comparison
ax = axes[0, 1]
bars = ax.barh(results_df['Model'], results_df['Precision'], color='lightcoral')
ax.set_xlabel('Precision', fontsize=12)
ax.set_title('Model Precision Comparison', fontsize=14, fontweight='bold')
ax.set_xlim([0.7, 1.0])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
            ha='left', va='center', fontweight='bold')

# Recall comparison
ax = axes[1, 0]
bars = ax.barh(results_df['Model'], results_df['Recall'], color='lightgreen')
ax.set_xlabel('Recall', fontsize=12)
ax.set_title('Model Recall Comparison', fontsize=14, fontweight='bold')
ax.set_xlim([0.7, 1.0])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
            ha='left', va='center', fontweight='bold')

# ROC-AUC comparison
ax = axes[1, 1]
bars = ax.barh(results_df['Model'], results_df['ROC-AUC'], color='plum')
ax.set_xlabel('ROC-AUC Score', fontsize=12)
ax.set_title('Model ROC-AUC Comparison', fontsize=14, fontweight='bold')
ax.set_xlim([0.7, 1.0])
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
            ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig7_model_performance_comparison.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig7_model_performance_comparison.png')}")
plt.close()

# ============================================================================
# 8. COMPREHENSIVE METRICS RADAR CHART
# ============================================================================
print("8. Creating radar chart for model comparison...")

from math import pi

categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
N = len(categories)

fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, polar=True)

angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

colors = ['b', 'r', 'g', 'orange', 'purple']

for idx, row in results_df.iterrows():
    values = row[categories].tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors[idx])
    ax.fill(angles, values, alpha=0.15, color=colors[idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=12)
ax.set_ylim(0.7, 1.0)
ax.set_title('Comprehensive Model Performance Comparison', size=16, fontweight='bold', y=1.08)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig8_radar_chart.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig8_radar_chart.png')}")
plt.close()

# ============================================================================
# 9. FEATURE IMPORTANCE VISUALIZATION
# ============================================================================
print("9. Creating feature importance visualization...")

feature_importance = pd.read_csv(os.path.join(results_dir, 'csv', 'feature_importance.csv'))
top_features = feature_importance.head(20)

fig, ax = plt.subplots(figsize=(12, 10))
bars = ax.barh(top_features['Feature'], top_features['Importance'], color='teal')
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
ax.invert_yaxis()

for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
            ha='left', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig9_feature_importance.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig9_feature_importance.png')}")
plt.close()

# ============================================================================
# 10. AGE DISTRIBUTION BY ATTRITION
# ============================================================================
print("10. Creating age distribution analysis...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
df_clean[df_clean['Attrition']=='No']['Age'].hist(bins=20, alpha=0.5, label='No Attrition', 
                                                     ax=axes[0], color='blue')
df_clean[df_clean['Attrition']=='Yes']['Age'].hist(bins=20, alpha=0.5, label='Attrition', 
                                                      ax=axes[0], color='red')
axes[0].set_xlabel('Age', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Age Distribution by Attrition Status', fontsize=14, fontweight='bold')
axes[0].legend()

# Violin plot
sns.violinplot(data=df_clean, x='Attrition', y='Age', ax=axes[1], palette='Set2')
axes[1].set_title('Age Distribution Comparison', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig10_age_distribution.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig10_age_distribution.png')}")
plt.close()

# ============================================================================
# 11. INCOME ANALYSIS
# ============================================================================
print("11. Creating income analysis...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Box plot
df_clean.boxplot(column='MonthlyIncome', by='Attrition', ax=axes[0])
axes[0].set_title('Monthly Income by Attrition', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Attrition', fontsize=12)
axes[0].set_ylabel('Monthly Income ($)', fontsize=12)
plt.sca(axes[0])
plt.suptitle('')

# Histogram
df_clean[df_clean['Attrition']=='No']['MonthlyIncome'].hist(bins=30, alpha=0.5, 
                                                              label='No Attrition', ax=axes[1], color='green')
df_clean[df_clean['Attrition']=='Yes']['MonthlyIncome'].hist(bins=30, alpha=0.5, 
                                                               label='Attrition', ax=axes[1], color='red')
axes[1].set_xlabel('Monthly Income ($)', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Income Distribution by Attrition', fontsize=14, fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig11_income_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig11_income_analysis.png')}")
plt.close()

# ============================================================================
# 12. YEARS AT COMPANY ANALYSIS
# ============================================================================
print("12. Creating tenure analysis...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution
df_clean.groupby(['YearsAtCompany', 'Attrition']).size().unstack(fill_value=0).plot(kind='bar', 
                                                                                       ax=axes[0], 
                                                                                       color=['lightblue', 'coral'])
axes[0].set_title('Years at Company vs Attrition', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Years at Company', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].legend(['No Attrition', 'Attrition'])
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')

# Average by attrition
avg_years = df_clean.groupby('Attrition')['YearsAtCompany'].mean()
bars = axes[1].bar(avg_years.index, avg_years.values, color=['lightblue', 'coral'])
axes[1].set_title('Average Years at Company', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Attrition', fontsize=12)
axes[1].set_ylabel('Average Years', fontsize=12)
for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig12_tenure_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: {os.path.join(figures_dir, 'fig12_tenure_analysis.png')}")
plt.close()

print("\n" + "="*80)
print("ALL VISUALIZATIONS COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\nGenerated 12 comprehensive figures in {figures_dir}/:")
print("  ✓ fig1_attrition_distribution.png")
print("  ✓ fig2_demographic_analysis.png")
print("  ✓ fig3_attrition_by_categories.png")
print("  ✓ fig4_numerical_analysis.png")
print("  ✓ fig5_correlation_heatmap.png")
print("  ✓ fig6_satisfaction_analysis.png")
print("  ✓ fig7_model_performance_comparison.png")
print("  ✓ fig8_radar_chart.png")
print("  ✓ fig9_feature_importance.png")
print("  ✓ fig10_age_distribution.png")
print("  ✓ fig11_income_analysis.png")
print("  ✓ fig12_tenure_analysis.png")
print("="*80)