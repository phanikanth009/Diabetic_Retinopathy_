
# RETINA AI - Automated Testing

This directory contains automated tests for the RETINA AI diabetic retinopathy classification project.

## Testing Framework

- pytest
- PyTorch
- Pillow

## Test Files

### 1. test_model.py

Tests the EfficientNet-B0 model.

- Verifies model architecture creation.
- Checks the five-class classification layer.
- Verifies model output dimensions.
- Checks numerical output validity.
- Verifies model parameter count.

### 2. test_inference.py

Tests the image inference pipeline.

- Creates a temporary RGB retinal image.
- Runs image prediction using EfficientNet-B0.
- Verifies prediction output fields.
- Checks the predicted severity class.
- Validates confidence percentage.
- Checks all five class probabilities.
- Verifies that probabilities sum to approximately 100%.

## Running Tests

Activate the project Conda environment:

```powershell
conda activate diabetic-retinopathy
```

Run all automated tests:

```powershell
python -m pytest tests -v
```

## Latest Test Results

| Test | Result |
|---|---|
| EfficientNet architecture | PASSED |
| Model parameter count | PASSED |
| Prediction output format | PASSED |
| Total tests | 3 PASSED |

## Purpose

Automated testing helps verify model architecture and inference functionality, detect software errors, and improve project reliability.

## Important Note

These tests verify software functionality. They do not establish clinical accuracy, medical safety, or suitability for real-world diagnosis.
