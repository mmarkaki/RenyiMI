#!/bin/bash

# Activate the virtual environment
source .venv/bin/activate

# Run the wavshape script with all arguments passed to this script
python wavshape.py "$@" 