#!/bin/bash

# SmartBG Remover — Backend Environment Setup Script
# Creates a Python virtual environment and installs all dependencies.

set -e

echo "==================================================="
echo "  SmartBG Remover — Environment Setup"
echo "==================================================="

# Step 1: Create virtual environment
echo "[1/4] Creating Python virtual environment: smartbg_env ..."
python3 -m venv smartbg_env

# Step 2: Activate virtual environment
echo "[2/4] Activating virtual environment ..."
source smartbg_env/bin/activate

# Step 3: Upgrade pip
echo "[3/4] Upgrading pip ..."
pip install --upgrade pip

# Step 4: Install dependencies
echo "[4/4] Installing dependencies from requirements.txt ..."
pip install -r requirements.txt

echo ""
echo "==================================================="
echo "  Setup complete!"
echo ""
echo "  To activate the environment in your current"
echo "  shell session, run:"
echo "    source smartbg_env/bin/activate"
echo ""
echo "  Then start the server with:"
echo "    uvicorn main:app --reload --port 8000"
echo "==================================================="
