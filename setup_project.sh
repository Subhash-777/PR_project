#!/bin/bash
# Quick project setup script

echo "========================================="
echo "MAAPL Project Setup"
echo "========================================="

# Create directory structure
echo "Creating directory structure..."
mkdir -p src/maapl/{core,memory,attention,utils}
mkdir -p evaluation
mkdir -p data/{maps,trajectories,anchors}
mkdir -p results/{plots,metrics}
mkdir -p notebooks
mkdir -p config

# Create __init__.py files
touch src/__init__.py
touch src/maapl/__init__.py
touch src/maapl/core/__init__.py
touch src/maapl/memory/__init__.py
touch src/maapl/attention/__init__.py
touch src/maapl/utils/__init__.py
touch evaluation/__init__.py

echo "✓ Directory structure created"

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

echo "✓ Dependencies installed"

# Install package in development mode
echo ""
echo "Installing MAAPL package..."
pip install -e .

echo "✓ Package installed"

echo ""
echo "========================================="
echo "Setup complete! Run: python run_demo.py"
echo "========================================="
