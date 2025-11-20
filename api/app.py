"""
FastAPI Application for Employee Attrition Prediction
Provides REST API endpoints for making predictions
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

# Initialize FastAPI app
app = FastAPI(
    title="Employee Attrition Prediction API",
    description="API for predicting employee attrition risk",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and preprocessor
# API file is in api/app.py, so parent is api/ directory
API_DIR = Path(__file__).parent
model_path = API_DIR / "models" / "best_model.pkl"
scaler_path = API_DIR / "models" / "scaler.pkl"
label_encoder_path = API_DIR / "models" / "label_encoder.pkl"

try:
    # Check if files exist
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    if not label_encoder_path.exists():
        raise FileNotFoundError(f"Label encoder file not found: {label_encoder_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    # Load feature names (required for proper preprocessing)
    feature_names_path = API_DIR / "models" / "feature_names.pkl"
    if feature_names_path.exists():
        with open(feature_names_path, 'rb') as f:
            expected_feature_names = pickle.load(f)
        print(f"✓ Models and feature names loaded successfully from {API_DIR / 'models'}")
    else:
        expected_feature_names = None
        print(f"⚠️  Feature names file not found. Some features may not match.")
        print(f"✓ Models loaded successfully from {API_DIR / 'models'}")
except FileNotFoundError as e:
    print(f"⚠️  Warning: Model files not found. Run model training first.")
    print(f"   Expected location: {API_DIR / 'models'}")
    print(f"   Error: {e}")
    print(f"   To fix: Run 'python employee_attrition_complete.py' to train and save models")
    model = None
    scaler = None
    label_encoder = None
    expected_feature_names = None
except Exception as e:
    print(f"⚠️  Error loading models: {e}")
    model = None
    scaler = None
    label_encoder = None
    expected_feature_names = None

# Define input schema
class EmployeeData(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Employee age")
    BusinessTravel: str = Field(..., description="Travel frequency: Non-Travel, Travel_Rarely, Travel_Frequently")
    DailyRate: int = Field(..., ge=0, description="Daily rate")
    Department: str = Field(..., description="Department name")
    DistanceFromHome: int = Field(..., ge=0, description="Distance from home in miles")
    Education: int = Field(..., ge=1, le=5, description="Education level (1-5)")
    EducationField: str = Field(..., description="Field of education")
    EmployeeCount: int = Field(default=1, description="Employee count")
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4, description="Environment satisfaction (1-4)")
    Gender: str = Field(..., description="Gender: Male or Female")
    HourlyRate: int = Field(..., ge=0, description="Hourly rate")
    JobInvolvement: int = Field(..., ge=1, le=4, description="Job involvement (1-4)")
    JobLevel: int = Field(..., ge=1, le=5, description="Job level (1-5)")
    JobRole: str = Field(..., description="Job role")
    JobSatisfaction: int = Field(..., ge=1, le=4, description="Job satisfaction (1-4)")
    MaritalStatus: str = Field(..., description="Marital status: Single, Married, Divorced")
    MonthlyIncome: int = Field(..., ge=0, description="Monthly income")
    MonthlyRate: int = Field(..., ge=0, description="Monthly rate")
    NumCompaniesWorked: int = Field(..., ge=0, description="Number of companies worked")
    OverTime: str = Field(..., description="Overtime: Yes or No")
    PercentSalaryHike: int = Field(..., ge=0, description="Percent salary hike")
    PerformanceRating: int = Field(..., ge=1, le=4, description="Performance rating (1-4)")
    RelationshipSatisfaction: int = Field(..., ge=1, le=4, description="Relationship satisfaction (1-4)")
    StandardHours: int = Field(default=80, description="Standard hours")
    StockOptionLevel: int = Field(..., ge=0, le=3, description="Stock option level (0-3)")
    TotalWorkingYears: int = Field(..., ge=0, description="Total working years")
    TrainingTimesLastYear: int = Field(..., ge=0, description="Training times last year")
    WorkLifeBalance: int = Field(..., ge=1, le=4, description="Work-life balance (1-4)")
    YearsAtCompany: int = Field(..., ge=0, description="Years at company")
    YearsInCurrentRole: int = Field(..., ge=0, description="Years in current role")
    YearsSinceLastPromotion: int = Field(..., ge=0, description="Years since last promotion")
    YearsWithCurrManager: int = Field(..., ge=0, description="Years with current manager")

    class Config:
        schema_extra = {
            "example": {
                "Age": 35,
                "BusinessTravel": "Travel_Rarely",
                "DailyRate": 1000,
                "Department": "Sales",
                "DistanceFromHome": 5,
                "Education": 3,
                "EducationField": "Life Sciences",
                "EmployeeCount": 1,
                "EnvironmentSatisfaction": 3,
                "Gender": "Male",
                "HourlyRate": 50,
                "JobInvolvement": 3,
                "JobLevel": 2,
                "JobRole": "Sales Executive",
                "JobSatisfaction": 3,
                "MaritalStatus": "Married",
                "MonthlyIncome": 5000,
                "MonthlyRate": 20000,
                "NumCompaniesWorked": 2,
                "OverTime": "No",
                "PercentSalaryHike": 15,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 3,
                "StandardHours": 80,
                "StockOptionLevel": 1,
                "TotalWorkingYears": 10,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 5,
                "YearsInCurrentRole": 3,
                "YearsSinceLastPromotion": 2,
                "YearsWithCurrManager": 3
            }
        }

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Prediction: 'Likely to Leave' or 'Likely to Stay'")
    probability: float = Field(..., ge=0, le=1, description="Probability of attrition (0-1)")
    risk_level: str = Field(..., description="Risk level: High, Medium, or Low")
    confidence: str = Field(..., description="Confidence level")

class BatchPredictionRequest(BaseModel):
    employees: List[EmployeeData]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

def preprocess_employee_data(data: EmployeeData) -> pd.DataFrame:
    """Preprocess employee data for prediction"""
    # Convert to dictionary
    employee_dict = data.dict()
    
    # Create DataFrame
    df = pd.DataFrame([employee_dict])
    
    # Feature engineering (same as training)
    df['TenureToAgeRatio'] = df['YearsAtCompany'] / df['Age']
    df['PromotionInterval'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
    df['IncomeToExperienceRatio'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)
    satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 
                        'RelationshipSatisfaction', 'WorkLifeBalance']
    df['AvgSatisfaction'] = df[satisfaction_cols].mean(axis=1)
    df['StabilityScore'] = df['YearsAtCompany'] - df['YearsWithCurrManager']
    
    # Drop columns that were dropped during training
    columns_to_drop = ['EmployeeCount', 'StandardHours']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # One-hot encode categorical variables
    categorical_features = ['BusinessTravel', 'Department', 'EducationField', 
                          'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
    
    # Perform one-hot encoding
    df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)
    
    # Align with expected feature names from training
    if expected_feature_names is not None:
        # Add missing columns (with 0 values)
        for col in expected_feature_names:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Remove extra columns that weren't in training
        df_encoded = df_encoded[expected_feature_names]
        
        # Ensure correct order
        df_encoded = df_encoded.reindex(columns=expected_feature_names, fill_value=0)
    
    return df_encoded

def get_risk_level(probability: float) -> tuple:
    """Determine risk level and confidence"""
    if probability >= 0.7:
        return "High", "Very High"
    elif probability >= 0.4:
        return "Medium", "Moderate"
    else:
        return "Low", "Low"

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Employee Attrition Prediction API",
        "version": "1.0.0",
        "status": "operational" if model is not None else "models_not_loaded",
        "endpoints": {
            "/predict": "POST - Single employee prediction",
            "/predict/batch": "POST - Batch predictions",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_attrition(employee: EmployeeData):
    """
    Predict attrition risk for a single employee
    
    Returns:
    - prediction: "Likely to Leave" or "Likely to Stay"
    - probability: Probability of attrition (0-1)
    - risk_level: High, Medium, or Low
    - confidence: Confidence level
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        # Preprocess data
        df_processed = preprocess_employee_data(employee)
        
        # Get feature names from training (in production, save this)
        # For now, align with what the model expects
        # This is a simplified version - in production, save feature names during training
        
        # Scale features
        df_scaled = scaler.transform(df_processed)
        df_scaled = pd.DataFrame(df_scaled, columns=df_processed.columns)
        
        # Make prediction
        prediction = model.predict(df_scaled)[0]
        probability = model.predict_proba(df_scaled)[0][1]
        
        # Determine risk level
        risk_level, confidence = get_risk_level(probability)
        
        prediction_text = "Likely to Leave" if prediction == 1 else "Likely to Stay"
        
        return PredictionResponse(
            prediction=prediction_text,
            probability=round(float(probability), 4),
            risk_level=risk_level,
            confidence=confidence
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_attrition(employees: BatchPredictionRequest):
    """
    Predict attrition risk for multiple employees at once
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    try:
        predictions = []
        
        for employee in employees.employees:
            # Preprocess
            df_processed = preprocess_employee_data(employee)
            
            # Scale
            df_scaled = scaler.transform(df_processed)
            df_scaled = pd.DataFrame(df_scaled, columns=df_processed.columns)
            
            # Predict
            prediction = model.predict(df_scaled)[0]
            probability = model.predict_proba(df_scaled)[0][1]
            
            # Risk level
            risk_level, confidence = get_risk_level(probability)
            prediction_text = "Likely to Leave" if prediction == 1 else "Likely to Stay"
            
            predictions.append(PredictionResponse(
                prediction=prediction_text,
                probability=round(float(probability), 4),
                risk_level=risk_level,
                confidence=confidence
            ))
        
        return BatchPredictionResponse(predictions=predictions)
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

