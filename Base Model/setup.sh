#!/bin/bash
# Setup script for EEG-fMRI denoising project

# Run from project root
cd "$(dirname "$0")"

echo "Setting up EEG-fMRI denoising environment..."

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

echo "Setup complete! Activate the environment with: source venv/bin/activate"