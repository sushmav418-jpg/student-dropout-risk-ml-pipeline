#!/bin/bash

# Student Dropout Risk Prediction - Deployment Script

echo "🚀 Starting Student Dropout Risk Prediction Deployment..."

# Check if models exist
if [ ! -d "../models" ]; then
    echo "❌ Models directory not found. Please run training first."
    exit 1
fi

# Check if virtual environment exists, create if not
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate  # On Windows, this would be venv\Scripts\activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r ../requirements.txt

# Start the API server
echo "🌐 Starting API server..."
cd ..
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

echo "✅ Deployment complete!"
echo "📊 API available at: http://localhost:8000"
echo "📖 Documentation at: http://localhost:8000/docs"
echo "💓 Health check at: http://localhost:8000/health"