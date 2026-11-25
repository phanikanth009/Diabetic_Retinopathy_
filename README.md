# RETINA AI

## Diabetic Retinopathy Detection & Five-Level Severity Classification Using Deep Learning

**RETINA AI** is a deep learning-based project designed to classify retinal fundus images into five stages of diabetic retinopathy severity using convolutional neural networks (CNNs) and transfer learning.

The project explores multiple deep learning approaches, addresses class imbalance, and evaluates model performance using standard classification metrics.

## 1. Project Objectives

- Develop a five-class diabetic retinopathy classification system.
- Explore CNN architectures and transfer learning.
- Address class imbalance using sampling and class-weighted loss.
- Evaluate models using Accuracy, Precision, Recall, F1-score, Balanced Accuracy, and Quadratic Weighted Kappa.
- Improve minority-class detection through model fine-tuning.

## 2. Dataset

This project uses the **APTOS 2019 Blindness Detection** dataset.

**Dataset source:** [APTOS 2019 Blindness Detection — Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection)

The dataset contains 3,662 retinal fundus images classified into five diabetic retinopathy severity levels.

### 2.1 Severity Classification

| Label | Severity |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

### 2.2 Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 2,563 | 70% |
| Validation | 549 | 15% |
| Testing | 550 | 15% |
| **Total** | **3,662** | **100%** |

The dataset was divided using stratified sampling to preserve class distribution across the training, validation, and testing sets.

## 3. Model Development Methodology

The project follows a structured deep learning workflow to develop, train, evaluate, and improve diabetic retinopathy classification models.

### 3.1 Data Preprocessing

The following preprocessing techniques were applied:

- Image verification and dataset inspection.
- Analysis of class distribution.
- Resizing images to 224 × 224 pixels.
- Image normalization using ImageNet statistics.
- Data augmentation using horizontal flipping, rotation, and color jitter.

### 3.2 Custom CNN Experiments

Multiple CNN approaches were explored:

- Baseline CNN.
- CNN with class-weighted loss.
- CNN with weighted random sampling.
- CNN with focal loss.
- Class-balanced CNN.

### 3.3 Transfer Learning

Pretrained architectures were evaluated:

- MobileNetV2.
- ResNet18.
- EfficientNet-B0.

Transfer learning was used to leverage pretrained image features and improve classification performance.

### 3.4 Model Improvement

The selected model was further improved using:

- Partial fine-tuning of pretrained layers.
- Weighted random sampling.
- Class-weighted Cross Entropy Loss.
- Model selection based on validation Macro F1-score.

EfficientNet-B0 was selected as the final model based on the validation experiments.

## 4. Model Evaluation

The final model was evaluated using the held-out test dataset to assess its classification performance across all five diabetic retinopathy severity levels.

### 4.1 Evaluation Metrics

The following metrics were used:

- **Accuracy:** Overall percentage of correctly classified images.
- **Macro Precision:** Average precision across all five classes.
- **Macro Recall:** Average recall across all five classes.
- **Macro F1-score:** Average F1-score across all five classes.
- **Weighted F1-score:** F1-score weighted by class support.
- **Balanced Accuracy:** Average recall across all classes.
- **Quadratic Weighted Kappa (QWK):** Measures agreement between actual and predicted severity levels while accounting for the ordinal nature of the classes.

### 4.2 Model Performance Comparison

The original and improved models were compared using the following results:

| Metric | Original Model | Improved Model |
|---|---:|---:|
| Accuracy | 72.55% | 71.64% |
| Macro Precision | 44.47% | 50.38% |
| Macro Recall | 40.98% | 48.04% |
| Macro F1-score | 39.75% | 48.79% |
| Weighted F1-score | 67.22% | 70.18% |
| Balanced Accuracy | 40.98% | 48.04% |
| QWK | 0.7090 | 0.7360 |

### 4.3 Key Improvements

The improved model achieved:

- 9.04 percentage-point improvement in Macro F1-score.
- 7.06 percentage-point improvement in Macro Recall.
- 7.06 percentage-point improvement in Balanced Accuracy.
- 2.96 percentage-point improvement in Weighted F1-score.
- An increase in QWK from 0.7090 to 0.7360.

Accuracy decreased slightly from 72.55% to 71.64%, demonstrating that improvements in minority-class performance do not necessarily increase overall accuracy.

## 5. Project Architecture

RETINA AI is organized into separate modules for model development, inference, API services, user interface, testing, and experiment documentation.

### 5.1 Project Folder Structure

```text
Diabetic_Retinopathy_/
│
├── api/
│   └── main.py
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│   ├── before_after_model_comparison.csv
│   ├── final_improved_classification_report.csv
│   ├── final_improvement_comparison.csv
│   ├── final_model_comparison.csv
│   ├── final_test_results.csv
│   ├── original_efficientnet_test_results.csv
│   │
│   └── graphs/
│       ├── before_after_model_comparison.png
│       ├── class_distribution.png
│       ├── cnn_model_comparison.png
│       ├── final_confusion_matrix.png
│       ├── final_eight_model_comparison.png
│       ├── final_improved_confusion_matrix.png
│       ├── retinal_samples.png
│       └── transfer_learning_comparison.png
│
├── data/
│   ├── raw/
│   │   └── APTOS 2019 Dataset
│   │
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── docs/
│
├── environments/
│   ├── environment.yml
│   └── README.md
│
├── models/
│   └── checkpoints/
│       ├── custom_cnn_baseline.pth
│       ├── custom_cnn_class_balanced.pth
│       ├── custom_cnn_focal.pth
│       ├── custom_cnn_sampler.pth
│       ├── custom_cnn_weighted.pth
│       ├── efficientnet_b0_best.pth
│       ├── efficientnet_b0_class_weighted_best.pth
│       ├── efficientnet_b0_finetuned_best.pth
│       ├── mobilenet_v2_best.pth
│       └── resnet18_best.pth
│
├── notebooks/
│   ├── 01_problem_statement.ipynb
│   ├── 02_data_dictionary.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_model_building.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_best_model.ipynb
│   ├── 08_predictions.ipynb
│   ├── 09_test_evaluation.ipynb
│   ├── 10_efficientnet_finetuning.ipynb
│   └── 11_final_improved_evaluation.ipynb
│
├── src/
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predict.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── efficientnet.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── eda.py
│   │   ├── split_dataset.py
│   │   └── visualize_samples.py
│   │
│   ├── __init__.py
│   └── README.md
│
├── tests/
│   ├── README.md
│   ├── test_inference.py
│   └── test_model.py
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── docker-requirements.txt
├── Dockerfile
├── README.md
└── requirements.txt


**Note:** This is based on the folders and files we've verified so far. The notebook names and some nested files are still placeholders or previously documented paths, not yet individually verified.

### 5.2 Main Components

| Component | Responsibility |
|---|---|
| `api/` | FastAPI backend for image prediction |
| `app/` | Streamlit user interface |
| `artifacts/` | Evaluation outputs and generated graphs |
| `data/` | Raw and processed dataset storage |
| `docs/` | Project documentation |
| `environments/` | Environment configuration |
| `models/` | Model checkpoint storage |
| `notebooks/` | Experiments, training, and evaluation |
| `src/` | Reusable model and inference code |
| `tests/` | Automated model and inference tests |

*Note: This is a documentation structure. Adjust filenames or folders if your actual project tree differs.*

## 6. Installation and Setup

Follow these steps to configure and run RETINA AI locally.

### 6.1 Prerequisites

Make sure the following software is installed:

- Python 3.11
- Anaconda or Miniconda
- Visual Studio Code
- Git
- Jupyter Notebook

### 6.2 Clone the Repository

```bash
git clone https://github.com/phanikanth009/Diabetic_Retinopathy_.git
```

Navigate to the project directory:

```bash
cd Diabetic_Retinopathy_
```

### 6.3 Create the Conda Environment

```bash
conda env create -f environments/environment.yml
```

Activate the environment:

```bash
conda activate diabetic-retinopathy
```

### 6.4 Install Dependencies Using pip (Alternative)

If you are not creating the environment from the YAML file, install the dependencies using:

```bash
pip install -r requirements.txt
```

### 6.5 Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks directory to explore the experiments, training workflows, and evaluation results.

### 6.6 Verify the Installation

Check the Python version:

```bash
python --version
```

Check the PyTorch installation:

```bash
python -c "import torch; print(torch.__version__)"
```

## 7. Running the Application

RETINA AI uses FastAPI for backend image prediction and Streamlit for the interactive user interface.

### 7.1 Start the FastAPI Backend

Open a terminal in the project root directory and activate the Conda environment:

```bash
conda activate diabetic-retinopathy
```

Start the FastAPI server:

```bash
uvicorn api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Access the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

### 7.2 Start the Streamlit Frontend

Open a second terminal in the project root directory and activate the same environment:

```bash
conda activate diabetic-retinopathy
```

Run the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

The application will normally open in your browser at:

```text
http://localhost:8501
```

### 7.3 Prediction Workflow

1. Open the RETINA AI web application.
2. Upload a retinal fundus image.
3. Submit the image for prediction.
4. The frontend sends the image to the FastAPI backend.
5. The trained model processes the image.
6. The application displays the predicted diabetic retinopathy severity class and confidence score.

**Note:** Keep the backend terminal running while using the Streamlit application.

## 8. Docker Deployment

RETINA AI includes Docker configuration for containerized application deployment.

### 8.1 Prerequisites

- Docker Desktop
- Docker Compose

### 8.2 Build and Start Containers

From the project root directory, run:

```bash
docker compose up --build
```

### 8.3 Stop Containers

To stop the running containers:

```bash
docker compose down
```

### 8.4 Docker Configuration Files

| File | Purpose |
|---|---|
| `Dockerfile` | Defines the application container image. |
| `docker-compose.yml` | Configures and manages application services. |
| `.dockerignore` | Excludes unnecessary files from the Docker build context. |
| `docker-requirements.txt` | Contains dependencies for the Docker environment. |

## 9. Technology Stack

RETINA AI uses the following technologies and frameworks.

### 9.1 Programming Language

- Python 3.11

### 9.2 Deep Learning

- PyTorch
- Torchvision
- Convolutional Neural Networks (CNNs)
- Transfer Learning
- MobileNetV2
- ResNet18
- EfficientNet-B0

### 9.3 Data Processing and Image Handling

- NumPy
- Pandas
- OpenCV
- Pillow

### 9.4 Model Evaluation and Visualization

- Scikit-learn
- Matplotlib
- Seaborn

### 9.5 Backend and Frontend

- FastAPI — REST API development.
- Uvicorn — ASGI server.
- Streamlit — Interactive web interface.

### 9.6 Development and Testing

- Anaconda / Miniconda
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub
- Pytest — Automated testing
- Docker — Containerization

## 10. Automated Testing

RETINA AI includes automated tests using the Pytest framework to verify the model architecture and image prediction functionality.

### 10.1 Test Coverage

The project includes the following tests:

| Test File | Test Description |
|---|---|
| `test_model.py` | Verifies the EfficientNet model architecture, five-class output layer, forward pass, and parameter count. |
| `test_inference.py` | Checks prediction output format, predicted class, confidence score, and class probabilities. |

### 10.2 Running the Tests

Activate the Conda environment:

```bash
conda activate diabetic-retinopathy
```

Run all automated tests:

```bash
python -m pytest tests -v
```

### 10.3 Test Results

The latest recorded test execution produced:

| Test File | Tests Passed |
|---|---:|
| `test_model.py` | 2 |
| `test_inference.py` | 1 |
| **Total** | **3** |

**Result:** 3 tests passed successfully.

These tests verify basic software functionality. They do not establish clinical accuracy, diagnostic reliability, or medical safety.

## 11. Limitations

Although RETINA AI demonstrates the application of deep learning to diabetic retinopathy classification, it has several limitations:

- **Class Imbalance:** Uneven distribution of severity classes can affect minority-class predictions.
- **Classification Challenges:** Severe and proliferative diabetic retinopathy cases can be difficult to distinguish.
- **Dataset Limitations:** Model performance depends on the quality, diversity, and size of the training dataset.
- **Generalization:** Performance on images from different cameras, hospitals, or patient populations may vary.
- **No Clinical Validation:** The system has not been clinically validated and is not approved for medical diagnosis.

## 12. Future Enhancements

Potential improvements include:

- Training with larger and more diverse retinal fundus datasets.
- Improving minority-class classification performance.
- Exploring Vision Transformers and advanced deep learning architectures.
- Adding explainable AI techniques such as Grad-CAM.
- Improving the user interface and prediction visualization.
- Deploying the application using cloud infrastructure.
- Conducting external validation using independent datasets.

## 13. Disclaimer

RETINA AI is an academic deep learning project developed for educational and research purposes.

It is not a medical device and must not be used as a substitute for professional eye examinations, clinical diagnosis, or medical advice.

All predictions should be interpreted as experimental model outputs rather than confirmed medical diagnoses.

## 14. Acknowledgements

This project was developed as part of an academic capstone project focused on applying deep learning techniques to medical image classification.

Special thanks to:

- The APTOS 2019 Blindness Detection competition organizers for providing the retinal fundus image dataset.
- The PyTorch and Torchvision communities for deep learning tools and pretrained architectures.
- The open-source Python community for the libraries and frameworks used in this project.

## 15. References

1. **APTOS 2019 Blindness Detection Dataset:**  
   https://www.kaggle.com/competitions/aptos2019-blindness-detection

2. **PyTorch Documentation:**  
   https://pytorch.org/docs/stable/index.html

3. **Torchvision Documentation:**  
   https://pytorch.org/vision/stable/index.html

4. **FastAPI Documentation:**  
   https://fastapi.tiangolo.com/

5. **Streamlit Documentation:**  
   https://docs.streamlit.io/

6. **Scikit-learn Documentation:**  
   https://scikit-learn.org/stable/

7. **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks:**  
   https://arxiv.org/abs/1905.11946

---

**Project:** RETINA AI  
**Domain:** Healthcare AI / Deep Learning / Medical Image Classification  
**Classification:** Five-Level Diabetic Retinopathy Severity Detection
