# 🚀 Quick Deployment Guide

## What's Been Created

I've implemented a complete deployment system with:

1. **FastAPI REST API** (`api/app.py`) - Production-ready API for predictions
2. **Streamlit Dashboard** (`dashboard/app.py`) - Interactive web interface
3. **MLflow Integration** (`mlflow_tracking.py`) - Model versioning and tracking

---

## 🎯 Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install fastapi uvicorn streamlit plotly requests mlflow
```

Or install everything:
```bash
pip install -r requirements.txt
```

### Step 2: Train Model (if not done already)
```bash
python employee_attrition_complete.py
```

This will:
- Train all models
- Save model artifacts to `api/models/`
- Generate all results

### Step 3: Start Services

#### Option A: Use the startup script (Mac/Linux)
```bash
./start_deployment.sh
```

#### Option B: Start manually

**Terminal 1 - API:**
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```
Visit: http://localhost:8000/docs

**Terminal 2 - Dashboard:**
```bash
streamlit run dashboard/app.py
```
Visit: http://localhost:8501

**Terminal 3 - MLflow:**
```bash
mlflow ui
```
Visit: http://localhost:5000

---

## 📋 What Each Component Does

### 1. FastAPI (`api/app.py`)
- **REST API** for making predictions
- **Single prediction** endpoint: `/predict`
- **Batch prediction** endpoint: `/predict/batch`
- **Auto-generated docs** at `/docs`
- **Health check** at `/health`

### 2. Streamlit Dashboard (`dashboard/app.py`)
- **Interactive web interface**
- **Single employee prediction** with form
- **Batch prediction** with CSV upload
- **Analytics dashboard** with charts
- **Model information** and performance metrics

### 3. MLflow (`mlflow_tracking.py`)
- **Model versioning** and tracking
- **Experiment comparison**
- **Model registry** for production
- **Performance metrics** logging

---

## 🧪 Test the API

### Using Python
```python
import requests

employee_data = {
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "Department": "Sales",
    "DistanceFromHome": 5,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 3,
    "Gender": "Male",
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Sales Executive",
    "JobSatisfaction": 3,
    "MaritalStatus": "Married",
    "MonthlyIncome": 5000,
    "NumCompaniesWorked": 2,
    "OverTime": "No",
    "PercentSalaryHike": 15,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 5,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 2,
    "YearsWithCurrManager": 3,
    "DailyRate": 1000,
    "EmployeeCount": 1,
    "HourlyRate": 50,
    "MonthlyRate": 20000,
    "StandardHours": 80
}

response = requests.post("http://localhost:8000/predict", json=employee_data)
print(response.json())
```

### Using cURL
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    ...
  }'
```

### Using the Dashboard
1. Start the dashboard
2. Go to "Single Prediction" page
3. Fill out the form
4. Click "Predict Attrition Risk"
5. See results with visualizations!

---

## 📁 Project Structure

```
Claud/
├── api/
│   ├── app.py              # FastAPI application
│   ├── save_model.py       # Model saving utility
│   └── models/             # Model artifacts (auto-created)
│       ├── best_model.pkl
│       ├── scaler.pkl
│       ├── label_encoder.pkl
│       └── feature_names.pkl
│
├── dashboard/
│   └── app.py              # Streamlit dashboard
│
├── mlflow_tracking.py      # MLflow utilities
├── start_deployment.sh     # Startup script
├── DEPLOYMENT_GUIDE.md     # Detailed guide
└── README_DEPLOYMENT.md    # This file
```

---

## 🎨 Dashboard Features

1. **Single Prediction**
   - Interactive form
   - Real-time predictions
   - Risk level visualization
   - Personalized recommendations

2. **Batch Prediction**
   - CSV upload
   - Bulk predictions
   - Results export

3. **Dashboard Analytics**
   - Overview statistics
   - Risk distribution charts
   - High-risk employee list
   - Probability distributions

4. **Model Info**
   - Performance comparison
   - Feature importance
   - API status

---

## 🔧 Troubleshooting

### API won't start
- Check if port 8000 is available
- Verify `api/models/` contains model files
- Run model training first

### Dashboard can't connect to API
- Ensure API is running
- Check API URL in dashboard sidebar
- Verify CORS is enabled

### MLflow not working
- Install MLflow: `pip install mlflow`
- Check file permissions
- Verify tracking URI

---

## 📚 Full Documentation

See `DEPLOYMENT_GUIDE.md` for:
- Detailed API documentation
- Security considerations
- Docker deployment
- Cloud deployment options
- Monitoring and logging
- Testing strategies

---

## ✅ Next Steps

1. ✅ Train model: `python employee_attrition_complete.py`
2. ✅ Start API: `uvicorn api.app:app --reload`
3. ✅ Start Dashboard: `streamlit run dashboard/app.py`
4. ✅ Test predictions via API or Dashboard
5. ✅ View MLflow: `mlflow ui`

**You're all set! 🎉**

