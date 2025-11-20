"""
MLflow Integration for Model Versioning and Tracking
Tracks experiments, models, and metrics
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
from pathlib import Path
import os

# Set MLflow tracking URI (local by default)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def log_model_experiment(model, model_name, metrics, params, X_train, y_train, 
                        X_test, y_test, feature_names=None, tags=None):
    """
    Log model experiment to MLflow
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    model_name : str
        Name of the model
    metrics : dict
        Dictionary of metrics (accuracy, precision, recall, etc.)
    params : dict
        Dictionary of hyperparameters
    X_train, y_train : arrays
        Training data
    X_test, y_test : arrays
        Test data
    feature_names : list
        List of feature names
    tags : dict
        Additional tags
    """
    
    # Start MLflow run
    with mlflow.start_run(run_name=model_name):
        
        # Log parameters
        mlflow.log_params(params)
        
        # Log metrics
        mlflow.log_metrics(metrics)
        
        # Log model
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name=f"attrition_{model_name.lower().replace(' ', '_')}"
        )
        
        # Log additional info
        if feature_names:
            mlflow.log_param("num_features", len(feature_names))
        
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        
        # Log tags
        if tags:
            mlflow.set_tags(tags)
        
        # Log dataset info
        dataset_info = {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "features": len(X_train.columns) if hasattr(X_train, 'columns') else X_train.shape[1]
        }
        mlflow.log_dict(dataset_info, "dataset_info.json")
        
        print(f"✓ Logged experiment: {model_name}")
        print(f"  Run ID: {mlflow.active_run().info.run_id}")
        print(f"  Metrics: {metrics}")

def log_best_model(model, metrics, params, experiment_name="Employee_Attrition"):
    """
    Log the best model as a production model
    """
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_name="Best_Model"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        
        # Log as production model
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="attrition_best_model"
        )
        
        # Mark as production
        client = MlflowClient()
        latest_version = client.get_latest_versions("attrition_best_model", stages=["None"])[0]
        client.transition_model_version_stage(
            name="attrition_best_model",
            version=latest_version.version,
            stage="Production"
        )
        
        print(f"✓ Logged best model to production")
        print(f"  Model: attrition_best_model")
        print(f"  Version: {latest_version.version}")

def load_model_from_mlflow(model_name="attrition_best_model", stage="Production"):
    """
    Load a model from MLflow registry
    """
    model_uri = f"models:/{model_name}/{stage}"
    model = mlflow.sklearn.load_model(model_uri)
    print(f"✓ Loaded model: {model_uri}")
    return model

def compare_experiments(experiment_name="Employee_Attrition"):
    """
    Compare all experiments in an experiment
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        print(f"Experiment '{experiment_name}' not found")
        return None
    
    client = MlflowClient()
    runs = client.search_runs(experiment.experiment_id)
    
    # Create comparison dataframe
    comparison_data = []
    for run in runs:
        comparison_data.append({
            'Run ID': run.info.run_id,
            'Model': run.data.tags.get('mlflow.runName', 'Unknown'),
            'Accuracy': run.data.metrics.get('Accuracy', None),
            'ROC-AUC': run.data.metrics.get('ROC-AUC', None),
            'Precision': run.data.metrics.get('Precision', None),
            'Recall': run.data.metrics.get('Recall', None),
            'F1-Score': run.data.metrics.get('F1-Score', None),
            'Start Time': run.info.start_time
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
    
    return comparison_df

def get_model_info(model_name="attrition_best_model"):
    """
    Get information about a registered model
    """
    client = MlflowClient()
    
    try:
        latest_versions = client.get_latest_versions(model_name)
        
        for version in latest_versions:
            print(f"\nModel: {model_name}")
            print(f"Version: {version.version}")
            print(f"Stage: {version.current_stage}")
            print(f"Created: {version.creation_timestamp}")
            
            # Get run info
            run = client.get_run(version.run_id)
            print(f"\nMetrics:")
            for key, value in run.data.metrics.items():
                print(f"  {key}: {value:.4f}")
            
            print(f"\nParameters:")
            for key, value in run.data.params.items():
                print(f"  {key}: {value}")
                
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("="*80)
    print("MLFLOW MODEL VERSIONING")
    print("="*80)
    print("\nThis script provides utilities for MLflow integration.")
    print("Use these functions in your model training script to track experiments.")
    print("\nTo start MLflow UI:")
    print("  mlflow ui")
    print("\nThen open: http://localhost:5000")
    print("="*80)

