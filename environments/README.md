# RETINA AI — Environment Setup

## Overview

This folder contains the environment configuration and Python dependencies required to run the RETINA AI project.

## Environment Details

- Environment Manager: Conda
- Environment Name: `diabetic-retinopathy`
- Python Version: 3.11
- Deep Learning Framework: PyTorch
- Hardware: CPU

## Setup Using Conda

Create the environment:

```bash
conda env create -f environments/environment.yml
```

Activate the environment:

```bash
conda activate diabetic-retinopathy
```

## Setup Using pip

Alternatively, create a Python environment and install dependencies:

```bash
python -m venv retina-env
```

Activate it on Windows:

```powershell
.\retina-env\Scripts\activate
```

Install dependencies:

```bash
pip install -r environments/requirements.txt
```

## Configuration Files

- `environment.yml` — Conda environment configuration.
- `requirements.txt` — Python package dependencies.

## Note

The project was developed and tested using Python 3.11 with CPU-based PyTorch.
