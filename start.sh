#!/bin/bash

# RAG API Startup Script
echo "🚀 Starting RAG API Server..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run setup.sh first."
    exit 1
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Check if required packages are installed
python -c "import chromadb, sentence_transformers, transformers, fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Required packages not found. Installing dependencies..."
    pip install -r requirements.txt
fi

# Start the server
echo "🌐 Starting FastAPI server on http://127.0.0.1:8000"
echo "📚 Interactive docs available at: http://127.0.0.1:8000/docs"
echo "💡 Press Ctrl+C to stop the server"
echo ""

python rag_chroma_api.py
