# 🩺 RETINA AI

## Diabetic Retinopathy Detection & Five-Level Severity Classification Using Deep Learning

**RETINA AI** is a deep learning-based application that analyzes retinal fundus images and classifies diabetic retinopathy (DR) into five severity levels using Convolutional Neural Networks (CNNs) and transfer learning.

The project uses **EfficientNet-B0** as its application model and provides an interactive interface built with **Streamlit** and **FastAPI**. It also includes Grad-CAM visual explanations, user authentication, detection history, downloadable PDF reports, and Docker-based deployment.

> ⚠️ **IMPORTANT MEDICAL DISCLAIMER**
>
> RETINA AI is an academic deep learning research prototype. It has not been clinically validated and is not intended for medical diagnosis, screening, treatment decisions, or clinical decision support. Its predictions are experimental model outputs and must not replace professional ophthalmological examination.

---

## 📌 1. Project Objectives

- Develop a five-class diabetic retinopathy classification system.
- Explore CNN architectures and transfer learning.
- Address class imbalance using sampling strategies and class-weighted loss.
- Evaluate models using multiple classification metrics.
- Improve minority-class classification performance.
- Integrate the trained model into a web application.
- Provide visual explanations using Grad-CAM.
- Generate downloadable PDF prediction reports.
- Maintain user-specific detection history.
- Implement a REST API using FastAPI.
- Containerize the application using Docker.

---

## 📂 2. Dataset

This project uses the **APTOS 2019 Blindness Detection** dataset.

**Dataset source:** [APTOS 2019 Blindness Detection — Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection)

The original dataset contains **3,662 retinal fundus image records** classified into five diabetic retinopathy severity levels.

### 2.1 Severity Classification

| Label | Severity |
|:---:|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

### 2.2 Leakage-Aware Dataset Preparation

An additional dataset preparation workflow was implemented to reduce exact-image duplication across training, validation, and testing.

The workflow includes:

- SHA-256 image hashing.
- Exact duplicate image identification.
- Grouping identical image contents.
- Exclusion of conflicting-label duplicate groups.
- Stratified group splitting.
- Independent verification of split integrity.

**Dataset preparation summary:**

| Dataset Preparation | Records |
|---|---:|
| Original records | 3,662 |
| Unique image contents | 3,534 |
| Duplicate groups | 123 |
| Conflicting-label groups | 30 |
| Excluded records | 62 |
| **Usable records** | **3,600** |

### 2.3 Leakage-Aware Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 2,520 | 70% |
| Validation | 540 | 15% |
| Testing | 540 | 15% |
| **Total** | **3,600** | **100%** |

The split was generated using stratified group splitting with seed `42`.

**Note:** This process isolates exact duplicate image contents across splits. Patient-level independence cannot be guaranteed because patient identifiers were not available.

---

## 🧠 3. Model Development Methodology

The project follows a structured deep learning workflow to develop, train, evaluate, and improve diabetic retinopathy classification models.

### 3.1 Data Preprocessing

The following preprocessing techniques were applied:

- Image verification and dataset inspection.
- Class distribution analysis.
- Image resizing to `224 × 224` pixels.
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

The selected application model uses:

- EfficientNet-B0 pretrained on ImageNet.
- Partial fine-tuning of pretrained layers.
- Class-weighted Cross Entropy Loss.
- Model selection based on validation Macro F1-score.

**Application checkpoint:**

```text
models/checkpoints/efficientnet_b0_class_weighted_best.pth
```

---

## 📊 4. Model Evaluation

The application model was evaluated using a held-out test dataset.

### 4.1 Evaluation Metrics

- **Accuracy:** Overall percentage of correctly classified images.
- **Macro Precision:** Average precision across all five classes.
- **Macro Recall:** Average recall across all five classes.
- **Macro F1-score:** Average F1-score across all five classes.
- **Weighted F1-score:** F1-score weighted by class support.
- **Balanced Accuracy:** Average recall across all classes.
- **Quadratic Weighted Kappa (QWK):** Measures agreement between actual and predicted severity levels while accounting for the ordinal nature of the classes.

### 4.2 Application Model — Final Test Results

**Model:** Fine-tuned EfficientNet-B0 + Class-Weighted Loss

| Metric | Test Result |
|---|---:|
| Accuracy | **71.64%** |
| Macro Precision | 50.38% |
| Macro Recall | 48.04% |
| Macro F1-score | 48.79% |
| Weighted F1-score | 70.18% |
| Balanced Accuracy | 48.04% |
| Quadratic Weighted Kappa | **0.7360** |

These are the recorded aggregate test results for the model used by the RETINA AI application.

### 4.3 Separate Leakage-Aware Experiment

A separate experiment was conducted using the leakage-aware dataset split and an EfficientNet-B0 model.

Its final test results were:

| Metric | Result |
|---|---:|
| Accuracy | **72.22%** |
| Macro Precision | 50.28% |
| Macro Recall | 42.31% |
| Macro F1-score | 41.70% |
| Weighted F1-score | 67.73% |
| Balanced Accuracy | 42.31% |
| Quadratic Weighted Kappa | **0.6951** |

The leakage-aware experiment is documented separately and is not the checkpoint currently used by the application.

**Important:** The application model and leakage-aware experiment use different evaluation splits and checkpoints. Their results should not be treated as a direct model comparison.

---

## 🏗️ 5. Project Architecture

RETINA AI uses a modular architecture consisting of a Streamlit frontend, FastAPI backend, deep learning inference module, explainability module, reporting module, and authentication/database layer.

### 5.1 System Workflow

1. The user registers or logs into RETINA AI.
2. The user uploads a retinal fundus image.
3. The Streamlit frontend sends the image to the FastAPI backend.
4. The backend preprocesses the image and runs EfficientNet-B0 inference.
5. The application returns the predicted severity and class probabilities.
6. The user can generate a Grad-CAM visual explanation.
7. The user can download a PDF report.
8. The prediction and associated report information are stored in user-specific detection history.

### 5.2 Main Project Structure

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
│   ├── leakage_aware_final_test_classification_report.csv
│   ├── leakage_aware_final_test_confusion_matrix.csv
│   ├── leakage_aware_final_test_metrics.json
│   ├── leakage_aware_training_history.csv
│   ├── original_efficientnet_test_results.csv
│   └── graphs/
│
├── backups/
│
├── database/
│   └── retina_ai.db
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── processed_leakage_aware/
│
├── docs/
│
├── environments/
│   ├── environment.yml
│   └── README.md
│
├── models/
│   └── checkpoints/
│       └── efficientnet_b0_class_weighted_best.pth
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
│   ├── 11_final_improved_evaluation.ipynb
│   ├── 12_leakage_aware_efficientnet_training.ipynb
│   └── 13_leakage_aware_final_test_evaluation.ipynb
│
├── src/
│   ├── auth/
│   │   └── database.py
│   ├── explainability/
│   │   └── gradcam.py
│   ├── inference/
│   │   └── predict.py
│   ├── models/
│   │   └── efficientnet.py
│   ├── preprocessing/
│   │   ├── create_leakage_aware_splits.py
│   │   ├── eda.py
│   │   ├── split_dataset.py
│   │   └── visualize_samples.py
│   └── reporting/
│       └── pdf_report.py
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
├── requirements.txt
└── README.md
```

*Note: Dataset files, model checkpoints, generated artifacts, and backup contents are not listed exhaustively.*

### 5.3 Main Components

| Component | Responsibility |
|---|---|
| `api/` | FastAPI backend and model prediction endpoints |
| `app/` | Streamlit frontend |
| `artifacts/` | Evaluation results and experiment outputs |
| `backups/` | Previous application versions |
| `database/` | Persistent SQLite database |
| `data/` | Raw and processed datasets |
| `models/` | Model checkpoint storage |
| `notebooks/` | Model experiments, training, and evaluation |
| `src/auth/` | User authentication and database operations |
| `src/explainability/` | Grad-CAM visual explanations |
| `src/inference/` | Model inference functionality |
| `src/models/` | Model architecture definitions |
| `src/preprocessing/` | Dataset preprocessing and split generation |
| `src/reporting/` | PDF report generation |
| `tests/` | Automated test files |

---

## ✨ 6. Application Features

### 6.1 Five-Class DR Classification

Classifies uploaded retinal fundus images into five severity categories:

- No DR
- Mild
- Moderate
- Severe
- Proliferative DR

The application displays the predicted severity and model confidence.

### 6.2 Five-Class Probability Distribution

Displays the model's predicted probabilities across all five severity categories, providing additional information about its classification output.

### 6.3 Grad-CAM Explainability

RETINA AI integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize image regions associated with the model's prediction.

The application provides:

- Original retinal fundus image.
- Grad-CAM heatmap.
- Grad-CAM overlay.

These visualizations illustrate model activation patterns. They do not establish the presence of lesions or prove clinical reasoning.

### 6.4 User Authentication

The application includes:

- User registration.
- User login and logout.
- Password hashing using Argon2.
- User-specific detection history.

### 6.5 Detection History

Previously analyzed images and their prediction results are stored in a persistent SQLite database.

History records include:

- Analysis timestamp.
- Image filename.
- Predicted severity.
- Confidence score.
- PDF Report ID, when generated.

### 6.6 PDF Report Generation

Users can download an individual PDF report for an image analysis.

Reports include:

- Unique Report ID.
- Report generation timestamp.
- Image filename.
- Model architecture and checkpoint information.
- Predicted severity and confidence.
- Five-class probability distribution.
- Uploaded retinal image.
- Optional Grad-CAM heatmap and overlay.
- Research and medical disclaimer.

### 6.7 Light and Dark Themes

The Streamlit interface supports light and dark themes for improved usability.

---

## 🔌 7. FastAPI Backend

RETINA AI uses FastAPI to expose model inference and explainability functionality.

### 7.1 API Endpoints

| Method | Endpoint | Description |
|:---:|---|---|
| GET | `/` | API root |
| GET | `/health` | API health check |
| POST | `/predict` | Five-class DR prediction |
| POST | `/explain` | Grad-CAM visual explanation |

### 7.2 Interactive API Documentation

After starting the backend, access the interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## ⚙️ 8. Installation and Local Setup

### 8.1 Prerequisites

- Python 3.11
- Anaconda or Miniconda
- Visual Studio Code
- Git
- Jupyter Notebook

### 8.2 Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Diabetic_Retinopathy_
```

### 8.3 Create the Conda Environment

The recommended setup uses the provided Conda environment configuration.

```bash
conda env create -f environments/environment.yml
```

Activate the environment:

```bash
conda activate diabetic-retinopathy
```

### 8.4 Install Dependencies Using pip (Alternative)

If you prefer a Python virtual environment instead of Conda:

```bash
python -m venv diabetic-retinopathy
```

Activate it on Windows PowerShell:

```powershell
.\diabetic-retinopathy\Scripts\Activate.ps1
```

Install the dependencies, including CPU-based PyTorch packages:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### 8.5 Verify Python and PyTorch

```bash
python --version
```

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The project is configured for CPU-based inference.

### 8.6 Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the `notebooks/` directory to explore the experiments, training workflows, and evaluation results.

---

## 🚀 9. Running the Application Locally

RETINA AI uses FastAPI for backend image prediction and Streamlit for its interactive frontend.

### 9.1 Start the FastAPI Backend

From the project root, activate the environment:

```bash
conda activate diabetic-retinopathy
```

Start the backend:

```bash
uvicorn api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### 9.2 Start the Streamlit Frontend

Open a second terminal in the project root.

Activate the environment:

```bash
conda activate diabetic-retinopathy
```

For Windows PowerShell, set the project root on the Python path:

```powershell
$env:PYTHONPATH = (Get-Location).Path
```

Start the application:

```powershell
python -m streamlit run .\app\streamlit_app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

**Note:** Keep the FastAPI backend running while using the Streamlit frontend.

---

## 🐳 10. Docker Deployment

RETINA AI includes Docker configuration for containerized deployment.

### 10.1 Prerequisites

- Docker Desktop
- Docker Compose

### 10.2 Build and Start Containers

From the project root:

```bash
docker compose up --build -d
```

### 10.3 Verify Containers

```bash
docker compose ps
```

### 10.4 Access the Application

| Service | URL |
|---|---|
| Streamlit application | http://localhost:8501 |
| FastAPI backend | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |

### 10.5 Stop Containers

```bash
docker compose down
```

The application uses a persistent database volume so user records and detection history can remain available across container recreation.

### 10.6 Docker Configuration Files

| File | Purpose |
|---|---|
| `Dockerfile` | Defines the application container image |
| `docker-compose.yml` | Configures and manages application services |
| `.dockerignore` | Excludes unnecessary files from the Docker build context |
| `docker-requirements.txt` | Contains Docker environment dependencies |

---

## 🧪 11. Automated Testing

The project includes a `tests/` directory for automated model and inference tests.

Run the available tests using:

```bash
python -m pytest tests -v
```

Automated tests verify software behavior and do not establish clinical accuracy, diagnostic reliability, or medical safety.

---

## 🛠️ 12. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | PyTorch, Torchvision |
| Architectures | CNN, MobileNetV2, ResNet18, EfficientNet-B0 |
| Image Processing | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Database | SQLite |
| Password Security | Argon2 |
| Explainable AI | Grad-CAM |
| PDF Reporting | ReportLab |
| Development | Jupyter Notebook, VS Code |
| Environment Management | Anaconda / Miniconda |
| Version Control | Git, GitHub |
| Containerization | Docker, Docker Compose |

---

## ⚠️ 13. Limitations

Although RETINA AI demonstrates the application of deep learning to diabetic retinopathy classification, it has several limitations:

- **Class Imbalance:** Uneven distribution of severity classes can affect minority-class predictions.
- **Classification Challenges:** Severe and proliferative diabetic retinopathy cases remain difficult to classify reliably.
- **Dataset Limitations:** Model performance depends on the quality, diversity, and size of the training dataset.
- **Generalization:** Performance on images from different cameras, hospitals, or patient populations may vary.
- **Explainability Limitations:** Grad-CAM visualizations show model activation patterns and do not prove lesion localization or clinical reasoning.
- **No Clinical Validation:** The system has not been clinically validated and is not approved for medical diagnosis.

---

## 🔮 14. Future Enhancements

Potential improvements include:

- Training with larger and more diverse retinal fundus datasets.
- Improving minority-class classification performance.
- Exploring Vision Transformers and advanced deep learning architectures.
- External validation using independent datasets.
- Improving prediction visualization and user experience.
- Adding additional patient-independent evaluation.
- Deploying the application using cloud infrastructure.

---

## 🙏 15. Acknowledgements

This project was developed as part of an academic capstone project focused on applying deep learning techniques to medical image classification.

Special thanks to:

- The APTOS 2019 Blindness Detection competition organizers for providing the retinal fundus image dataset.
- The PyTorch and Torchvision communities for deep learning tools and pretrained architectures.
- The open-source Python community for the libraries and frameworks used in this project.

---

## 📚 16. References

1. [APTOS 2019 Blindness Detection Dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
2. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
3. [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
4. [FastAPI Documentation](https://fastapi.tiangolo.com/)
5. [Streamlit Documentation](https://docs.streamlit.io/)
6. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
7. [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)

---

**Project:** RETINA AI  
**Domain:** Healthcare AI / Deep Learning / Medical Image Classification  
**Classification:** Five-Level Diabetic Retinopathy Severity Detection  
**Application Model:** Fine-tuned EfficientNet-B0 + Class-Weighted Loss  
**Backend:** FastAPI  
**Frontend:** Streamlit  
**Deployment:** Docker + Docker Compose

**Developed as an academic deep learning capstone project.**