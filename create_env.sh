#!/usr/bin/env bash
set -e

# Enable libmamba solver
conda install -n base conda-libmamba-solver -y
conda config --set solver libmamba

# Check if environment exists
if conda env list | grep -q '^py-r-env\s'; then
    echo "Environment 'py-r-env' already exists. Updating..."
    conda env update -f environment.yml --prune
else
    echo "Creating environment 'py-r-env'..."
    conda env create -f environment.yml
fi

# Activate the environment
conda activate py-r-env

echo "Environment 'py-r-env' is ready and activated."

