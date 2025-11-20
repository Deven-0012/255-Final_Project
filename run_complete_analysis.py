"""
Master Script to Run Complete Employee Attrition Analysis
This script executes all analysis steps in the correct order.

Usage:
    python run_complete_analysis.py
"""

import subprocess
import sys
import os
from pathlib import Path

def run_script(script_name, description):
    """Run a Python script and handle errors."""
    print("\n" + "="*80)
    print(f"RUNNING: {description}")
    print("="*80)
    
    if not os.path.exists(script_name):
        print(f"❌ ERROR: {script_name} not found!")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        print(f"✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ ERROR: {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"❌ ERROR: {description} failed with error: {str(e)}")
        return False

def main():
    """Main execution function."""
    print("="*80)
    print("EMPLOYEE ATTRITION PREDICTION - COMPLETE ANALYSIS PIPELINE")
    print("="*80)
    print("\nThis script will run all analysis steps in sequence:")
    print("  1. Main ML Pipeline (model training and evaluation)")
    print("  2. Visualization Generation")
    print("  3. Interpretability Analysis (SHAP & LIME)")
    print("\nNote: Each step may take several minutes to complete.")
    print("="*80)
    
    # Check if dataset exists
    dataset_path = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    if not os.path.exists(dataset_path):
        print(f"\n❌ ERROR: Dataset not found: {dataset_path}")
        print("Please ensure the dataset is in the current directory.")
        return False
    
    print(f"\n✓ Dataset found: {dataset_path}")
    
    # Step 1: Main ML Pipeline
    success = run_script(
        "employee_attrition_complete.py",
        "Main ML Pipeline - Model Training and Evaluation"
    )
    
    if not success:
        print("\n⚠️  WARNING: Main pipeline failed. Continuing with next steps...")
        print("   (Some visualizations may not work without model results)")
    
    # Check if required output files exist
    required_files = ["model_comparison_results.csv", "feature_importance.csv"]
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"\n⚠️  WARNING: Missing required files: {missing_files}")
        print("   Visualization script may fail. Continuing anyway...")
    
    # Step 2: Visualization Generation
    success_viz = run_script(
        "visualization_script.py",
        "Visualization Generation"
    )
    
    if not success_viz:
        print("\n⚠️  WARNING: Visualization generation failed.")
    
    # Step 3: Interpretability Analysis
    success_interp = run_script(
        "interpretability_analysis.py",
        "Interpretability Analysis (SHAP & LIME)"
    )
    
    if not success_interp:
        print("\n⚠️  WARNING: Interpretability analysis failed.")
    
    # Summary
    print("\n" + "="*80)
    print("ANALYSIS PIPELINE COMPLETION SUMMARY")
    print("="*80)
    
    results = {
        "Main ML Pipeline": success,
        "Visualization Generation": success_viz,
        "Interpretability Analysis": success_interp
    }
    
    for step, status in results.items():
        status_symbol = "✓" if status else "❌"
        print(f"{status_symbol} {step}: {'SUCCESS' if status else 'FAILED'}")
    
    all_success = all(results.values())
    
    if all_success:
        print("\n🎉 ALL STEPS COMPLETED SUCCESSFULLY!")
        print("\nGenerated Files:")
        print("  - CSV Results: model_comparison_results.csv, feature_importance.csv, etc.")
        print("  - Visualizations: fig1_*.png through fig12_*.png")
        print("  - SHAP Plots: shap_*.png")
        print("  - LIME Explanations: lime_*.png and lime_*.html")
    else:
        print("\n⚠️  SOME STEPS FAILED. Please check the error messages above.")
        print("   You may need to run individual scripts separately.")
    
    print("="*80)
    
    return all_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

