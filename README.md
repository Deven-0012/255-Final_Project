# Employee Attrition Prediction using Machine Learning

## 📋 Project Overview

This project implements a comprehensive machine learning pipeline to predict employee attrition using the IBM HR Analytics dataset. The goal is to help organizations identify at-risk employees and take proactive retention measures.

**Course:** Data Mining – Final Project  
**Instructor:** Prof. Gautam Krishna  
**Team Members:** Weiyu Wang, Deven Desai, Aarsh Sheth  
**Due Date:** October 24, 2025

## 🎯 Objectives

- Build predictive models to categorize employees as "likely to leave" or "likely to remain"
- Compare performance of 5 classic machine learning algorithms
- Identify key factors influencing employee attrition
- Provide interpretable, actionable insights for HR decision-making
- Address ethical considerations in HR analytics

## 📊 Dataset

**Source:** IBM HR Analytics Employee Attrition Dataset

- **Records:** 1,470 employees
- **Features:** 35 attributes including:
  - Demographic information (Age, Gender, Marital Status)
  - Job-related factors (Department, Job Role, Years at Company)
  - Satisfaction metrics (Job Satisfaction, Work-Life Balance)
  - Compensation data (Monthly Income, Salary Hike)
- **Target Variable:** Attrition (Yes/No)

## 🛠️ Technologies Used

### Programming Language
- Python 3.x

### Core Libraries
- **pandas, numpy:** Data manipulation and numerical operations
- **scikit-learn:** Machine learning models and evaluation
- **matplotlib, seaborn:** Data visualization
- **imbalanced-learn:** SMOTE for class imbalance handling
- **SHAP:** Model interpretability and feature importance
- **LIME:** Local interpretable model explanations

## 📁 Project Structure

```
Claud/
│
├── employee_attrition_complete.py    # Main ML pipeline script
├── propressing and clean.py          # Data preprocessing script
├── visualization_script.py           # Comprehensive visualizations
├── interpretability_analysis.py      # SHAP & LIME analysis
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
│
├── WA_Fn-UseC_-HR-Employee-Attrition.csv  # Dataset
│
└── results/                          # All output files (auto-created)
    ├── csv/                          # CSV result files
    │   ├── model_comparison_results.csv
    │   ├── feature_importance.csv
    │   ├── test_predictions.csv
    │   ├── shap_feature_importance.csv
    │   └── shap_lime_comparison.csv
    ├── figures/                      # All visualization PNG files
    │   ├── fig1_attrition_distribution.png
    │   ├── fig2_demographic_analysis.png
    │   ├── fig3_attrition_by_categories.png
    │   ├── fig4_numerical_analysis.png
    │   ├── fig5_correlation_heatmap.png
    │   ├── fig6_satisfaction_analysis.png
    │   ├── fig7_model_performance_comparison.png
    │   ├── fig8_radar_chart.png
    │   ├── fig9_feature_importance.png
    │   ├── fig10_age_distribution.png
    │   ├── fig11_income_analysis.png
    │   ├── fig12_tenure_analysis.png
    │   ├── shap_summary_plot.png
    │   ├── shap_bar_plot.png
    │   ├── shap_waterfall_plot.png
    │   ├── shap_partial_dependence.png
    │   ├── lime_high_risk_employee.png
    │   ├── lime_low_risk_employee.png
    │   ├── lime_multiple_instances.png
    │   └── shap_lime_comparison.png
    ├── lime/                         # LIME HTML explanations
    │   ├── lime_explanation_high_risk.html
    │   └── lime_explanation_low_risk.html
    └── output.xlsx                   # Excel statistics file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this repository**

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure the dataset is in the project directory:**
   - File: `WA_Fn-UseC_-HR-Employee-Attrition.csv`

## 📝 Usage

### Quick Start: Run Complete Analysis

To run all analysis steps in sequence:

```bash
python run_complete_analysis.py
```

This will execute:
1. Main ML Pipeline
2. Visualization Generation
3. Interpretability Analysis

### Step-by-Step Execution

### Step 1: Run Main ML Pipeline

Execute the main script to train models and generate predictions:

```bash
python employee_attrition_complete.py
```

This script will:
- Load and preprocess the data
- Perform feature engineering
- Handle class imbalance using SMOTE
- Train 5 ML models with hyperparameter tuning:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - K-Nearest Neighbors
  - Support Vector Machine
- Compare model performance
- Save results to CSV files

**Expected Output:**
- `results/csv/model_comparison_results.csv` - Performance metrics for all models
- `results/csv/feature_importance.csv` - Feature importance scores
- `results/csv/test_predictions.csv` - Predictions on test set

### Step 2: Generate Visualizations

Create comprehensive visualizations:

```bash
python visualization_script.py
```

**Generated Visualizations:**
All saved to `results/figures/`:
- Attrition distribution analysis
- Demographic analysis
- Attrition rates by categories
- Numerical features analysis
- Correlation heatmap
- Satisfaction scores analysis
- Model performance comparison
- Feature importance charts

### Step 3: Interpretability Analysis

Run SHAP and LIME analysis for model interpretability:

```bash
python interpretability_analysis.py
```

**Generated Files:**
All saved to `results/`:
- `figures/` - SHAP plots (summary, bar, waterfall, partial dependence)
- `figures/` - LIME visualizations (high-risk, low-risk, multiple instances)
- `lime/` - HTML interactive explanations
- `csv/` - Comparative analysis (SHAP vs LIME)

### Step 4: Data Preprocessing (Optional)

If you need to run preprocessing separately:

```bash
python "propressing and clean.py"
```

This generates:
- `results/output.xlsx` - Statistical summaries and crosstabs
- `results/figures/` - Attrition rate plots by category

## 📊 Models Implemented

### 1. Logistic Regression
- **Type:** Linear classifier
- **Hyperparameters:** C, penalty, solver
- **Use Case:** Baseline model, interpretable coefficients

### 2. Decision Tree
- **Type:** Tree-based classifier
- **Hyperparameters:** max_depth, min_samples_split, min_samples_leaf, criterion
- **Use Case:** Interpretable rules, feature interactions

### 3. Random Forest
- **Type:** Ensemble of decision trees
- **Hyperparameters:** n_estimators, max_depth, min_samples_split, min_samples_leaf
- **Use Case:** High performance, feature importance

### 4. K-Nearest Neighbors (KNN)
- **Type:** Instance-based classifier
- **Hyperparameters:** n_neighbors, weights, metric
- **Use Case:** Non-parametric, local patterns

### 5. Support Vector Machine (SVM)
- **Type:** Kernel-based classifier
- **Hyperparameters:** C, kernel, gamma
- **Use Case:** Complex decision boundaries

## 📈 Evaluation Metrics

Models are evaluated using:

- **Accuracy:** Overall correctness
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under the ROC curve

## 🔍 Key Features

### Feature Engineering

1. **TenureToAgeRatio:** YearsAtCompany / Age
2. **PromotionInterval:** YearsSinceLastPromotion / (YearsAtCompany + 1)
3. **IncomeToExperienceRatio:** MonthlyIncome / (TotalWorkingYears + 1)
4. **AvgSatisfaction:** Average of all satisfaction metrics
5. **StabilityScore:** YearsAtCompany - YearsWithCurrManager

### Class Imbalance Handling

- **SMOTE (Synthetic Minority Over-sampling Technique)**
  - Generates synthetic samples for minority class
  - Balances the dataset before training

### Model Interpretability

#### SHAP (SHapley Additive exPlanations)
- **Global Interpretability:** Feature importance across all predictions
- **Local Interpretability:** Individual prediction explanations
- **Partial Dependence:** Feature effect visualization

#### LIME (Local Interpretable Model-agnostic Explanations)
- **Local Explanations:** Per-instance feature contributions
- **Interactive HTML:** Detailed explanations for specific employees

## 📊 Expected Results

### Model Performance

Typical performance metrics (may vary based on data):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | ~0.95 | ~0.94 | ~0.96 | ~0.95 | ~0.99 |
| Logistic Regression | ~0.88 | ~0.87 | ~0.89 | ~0.88 | ~0.95 |
| Decision Tree | ~0.92 | ~0.91 | ~0.93 | ~0.92 | ~0.97 |
| KNN | ~0.90 | ~0.89 | ~0.91 | ~0.90 | ~0.96 |
| SVM | ~0.89 | ~0.88 | ~0.90 | ~0.89 | ~0.95 |

### Key Insights

Based on interpretability analysis, top factors influencing attrition:

1. **Overtime Status** - Employees working overtime are at higher risk
2. **Job Satisfaction** - Lower satisfaction correlates with higher attrition
3. **Monthly Income** - Compensation plays a significant role
4. **Years at Company** - Early career employees (1-3 years) are more likely to leave
5. **Work-Life Balance** - Poor balance increases attrition risk
6. **Years Since Last Promotion** - Lack of career growth opportunities
7. **Age** - Younger employees tend to have higher turnover
8. **Business Travel** - Frequent travel may impact retention

## 💡 Recommendations for HR

1. **Monitor High-Risk Employees:**
   - Track employees with low satisfaction scores
   - Identify those working excessive overtime
   - Focus on employees in their first 2-3 years

2. **Compensation Review:**
   - Ensure competitive salaries, especially for experienced employees
   - Review income-to-experience ratios

3. **Career Development:**
   - Provide clear promotion paths
   - Regular performance reviews and feedback
   - Training and skill development opportunities

4. **Work-Life Balance:**
   - Implement flexible work arrangements
   - Monitor and limit overtime hours
   - Support employee well-being programs

5. **Manager Relationships:**
   - Improve manager-employee communication
   - Training for managers on employee retention
   - Regular check-ins and feedback sessions

## ⚠️ Ethical Considerations

### Data Privacy
- Employee data should be anonymized and protected
- Compliance with GDPR, CCPA, and other privacy regulations
- Secure storage and access controls

### Bias and Fairness
- Models should be evaluated for demographic bias
- Regular audits for fairness across gender, age, ethnicity
- Transparent decision-making processes

### Responsible Use
- Predictions should support, not replace, human judgment
- Focus on retention support, not punitive measures
- Employee consent and transparency about data usage

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors:**
   ```bash
   pip install --upgrade -r requirements.txt
   ```

2. **Memory Issues:**
   - Reduce sample size in interpretability_analysis.py
   - Use smaller hyperparameter grids

3. **SHAP Installation:**
   ```bash
   pip install shap
   ```

4. **LIME Installation:**
   ```bash
   pip install lime
   ```

## 📚 References

- IBM HR Analytics Employee Attrition Dataset
- SHAP Documentation: https://shap.readthedocs.io/
- LIME Documentation: https://github.com/marcotcr/lime
- Scikit-learn Documentation: https://scikit-learn.org/

## 👥 Team

- **Weiyu Wang**
- **Deven Desai**
- **Aarsh Sheth**

## 📄 License

This project is for educational purposes as part of the Data Mining course.

## 🙏 Acknowledgments

- Prof. Gautam Krishna for guidance and instruction
- IBM for providing the HR Analytics dataset
- Open-source community for excellent ML libraries

---

**Note:** This project is designed for educational purposes. When implementing in production, ensure proper data governance, model validation, and ethical AI practices.

