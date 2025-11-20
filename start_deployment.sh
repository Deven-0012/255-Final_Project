#!/bin/bash

# Employee Attrition Prediction - Deployment Startup Script
# This script helps you start all deployment components

echo "=========================================="
echo "Employee Attrition Prediction Deployment"
echo "=========================================="
echo ""

# Check if models exist
if [ ! -f "api/models/best_model.pkl" ]; then
    echo "⚠️  Model files not found!"
    echo "   Please run: python employee_attrition_complete.py"
    echo "   This will train the model and save artifacts."
    echo ""
    read -p "Do you want to train the model now? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Training model..."
        python employee_attrition_complete.py
    else
        echo "Exiting. Please train the model first."
        exit 1
    fi
fi

echo "✅ Model files found!"
echo ""

# Menu
echo "Select what to start:"
echo "1) API Server (FastAPI)"
echo "2) Dashboard (Streamlit)"
echo "3) MLflow UI"
echo "4) All of the above (in separate terminals)"
echo "5) Exit"
echo ""

read -p "Enter choice [1-5]: " choice

case $choice in
    1)
        echo ""
        echo "Starting API Server..."
        echo "API will be available at: http://localhost:8000"
        echo "API Docs: http://localhost:8000/docs"
        echo ""
        uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    2)
        echo ""
        echo "Starting Dashboard..."
        echo "Dashboard will open at: http://localhost:8501"
        echo ""
        streamlit run dashboard/app.py
        ;;
    3)
        echo ""
        echo "Starting MLflow UI..."
        echo "MLflow UI will be available at: http://localhost:5000"
        echo ""
        mlflow ui
        ;;
    4)
        echo ""
        echo "Starting all services..."
        echo ""
        echo "Opening API in new terminal..."
        osascript -e 'tell app "Terminal" to do script "cd \"'"$(pwd)"'\" && uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload"'
        sleep 2
        
        echo "Opening Dashboard in new terminal..."
        osascript -e 'tell app "Terminal" to do script "cd \"'"$(pwd)"'\" && streamlit run dashboard/app.py"'
        sleep 2
        
        echo "Opening MLflow UI in new terminal..."
        osascript -e 'tell app "Terminal" to do script "cd \"'"$(pwd)"'\" && mlflow ui"'
        
        echo ""
        echo "✅ All services started!"
        echo ""
        echo "API: http://localhost:8000"
        echo "Dashboard: http://localhost:8501"
        echo "MLflow: http://localhost:5000"
        ;;
    5)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice. Exiting..."
        exit 1
        ;;
esac

