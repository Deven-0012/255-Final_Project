"""
Save trained model, scaler, and label encoder for API use
Run this after training the model in employee_attrition_complete.py
"""

import pickle
import os
from pathlib import Path
import sys

# Add parent directory to path to import from main script
sys.path.append(str(Path(__file__).parent.parent))

def save_model_artifacts(model, scaler, label_encoder, feature_names=None):
    """Save model artifacts for API deployment"""
    
    # Create models directory
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    # Save model
    model_path = models_dir / "best_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Saved model: {model_path}")
    
    # Save scaler
    scaler_path = models_dir / "scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Saved scaler: {scaler_path}")
    
    # Save label encoder
    label_encoder_path = models_dir / "label_encoder.pkl"
    with open(label_encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"✓ Saved label encoder: {label_encoder_path}")
    
    # Save feature names if provided
    if feature_names is not None:
        feature_names_path = models_dir / "feature_names.pkl"
        with open(feature_names_path, 'wb') as f:
            pickle.dump(feature_names, f)
        print(f"✓ Saved feature names: {feature_names_path}")
    
    print(f"\n✓ All model artifacts saved to {models_dir}/")
    print("  You can now start the API with: python api/app.py")

if __name__ == "__main__":
    print("="*80)
    print("MODEL ARTIFACT SAVING UTILITY")
    print("="*80)
    print("\nThis script should be called from employee_attrition_complete.py")
    print("after model training is complete.")
    print("\nAlternatively, you can modify employee_attrition_complete.py to")
    print("automatically save artifacts after training.")
    print("="*80)

