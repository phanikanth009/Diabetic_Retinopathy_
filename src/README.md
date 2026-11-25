
# RETINA AI - Source Code Documentation

This directory contains the reusable Python modules developed for the RETINA AI diabetic retinopathy classification project.

## Directory Structure

```text
src/
├── __init__.py
│
├── inference/
│   ├── __init__.py
│   └── predict.py
│
├── models/
│   ├── __init__.py
│   └── efficientnet.py
│
└── preprocessing/
    ├── __init__.py
    ├── eda.py
    ├── split_dataset.py
    └── visualize_samples.py
```

## 1. Models

**Location:** `src/models/`

Contains the deep learning model architecture and checkpoint-loading functionality.

- `efficientnet.py`
  - Creates the EfficientNet-B0 architecture.
  - Configures the five-class classification layer.
  - Loads the trained model checkpoint.
  - Prepares the model for CPU inference.

## 2. Inference

**Location:** `src/inference/`

Contains reusable image prediction functionality.

- `predict.py`
  - Loads and preprocesses retinal images.
  - Applies image resizing and ImageNet normalization.
  - Performs model inference.
  - Calculates softmax probabilities.
  - Returns the predicted severity class and confidence.

## 3. Preprocessing

**Location:** `src/preprocessing/`

Contains dataset exploration, splitting and visualization scripts.

- `eda.py`
  - Loads dataset information.
  - Validates image availability.
  - Examines class distribution.
  - Generates the class distribution graph.
  - Inspects image dimensions.

- `split_dataset.py`
  - Matches dataset records with image files.
  - Creates stratified training, validation and testing splits.
  - Uses a fixed random seed for reproducibility.
  - Prevents accidental overwriting of existing splits.

- `visualize_samples.py`
  - Selects retinal images from all five severity classes.
  - Generates a sample visualization.
  - Saves the visualization in the project artifacts directory.

## 4. Package Initialization

The `__init__.py` files identify the source directories as Python packages and support organized module imports.

## Technologies Used

- Python 3.11
- PyTorch
- Torchvision
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## Important Notes

- The trained model checkpoint is stored separately in `models/checkpoints/`.
- The dataset is stored in `data/raw/`.
- Processed dataset splits are stored in `data/processed/`.
- Generated graphs are stored in `artifacts/graphs/`.
- The FastAPI backend and Streamlit frontend remain separate application components.

## Project Purpose

The `src/` directory promotes modularity, code reusability and maintainability by separating model development, image inference and data preprocessing functionality.
