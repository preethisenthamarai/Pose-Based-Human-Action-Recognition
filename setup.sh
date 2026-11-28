#!/usr/bin/env bash
set -e
echo "Pose Action Recognition - one-time setup"
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo
echo "Setup finished. To use the project later, run:  source venv/bin/activate"
