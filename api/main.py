from pathlib import Path
from io import BytesIO
import base64
from threading import Lock

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

from src.explainability.gradcam import generate_gradcam


# --------------------------------------------------
# RETINA AI - FASTAPI BACKEND
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "efficientnet_b0_class_weighted_best.pth"
)

DEVICE = torch.device("cpu")
NUM_CLASSES = 5

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

app = FastAPI(
    title="RETINA AI API",
    description="Five-class diabetic retinopathy classification API with Grad-CAM explanations",
    version="1.1.0"
)

model = None
model_lock = Lock()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_retina_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    retina_model = models.efficientnet_b0(weights=None)

    retina_model.classifier[1] = nn.Linear(
        retina_model.classifier[1].in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    retina_model.load_state_dict(checkpoint)
    retina_model.to(DEVICE)
    retina_model.eval()

    return retina_model


@app.on_event("startup")
def initialize_model():

    global model

    model = load_retina_model()

    print("RETINA AI model loaded successfully.")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "project": "RETINA AI",
        "message": "Diabetic Retinopathy Classification API",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE)
    }


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

@app.post("/predict")
async def predict_retinopathy(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available."
        )

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    try:

        image_bytes = await file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

        with model_lock:
            with torch.inference_mode():

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )[0]

                predicted_index = int(
                    torch.argmax(probabilities).item()
                )

        return {
            "project": "RETINA AI",
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(
                float(probabilities[predicted_index]) * 100, 2
            ),
            "probabilities": {
                CLASS_NAMES[i]: round(
                    float(probabilities[i]) * 100, 2
                )
                for i in range(NUM_CLASSES)
            },
            "disclaimer": (
                "Academic research prototype only. "
                "Not validated for clinical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Image prediction failed: {str(error)}"
        )


# --------------------------------------------------
# GRAD-CAM EXPLANATION
# --------------------------------------------------

@app.post("/explain")
async def explain_retinopathy(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available."
        )

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    try:

        image_bytes = await file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        with model_lock:
            result = generate_gradcam(
                model=model,
                image=image
            )

        predicted_index = result["predicted_class_index"]

        probabilities = result["probabilities"]

        heatmap_buffer = BytesIO()
        result["colored_heatmap"].save(
            heatmap_buffer,
            format="PNG"
        )

        overlay_buffer = BytesIO()
        result["overlay"].save(
            overlay_buffer,
            format="PNG"
        )

        heatmap_base64 = base64.b64encode(
            heatmap_buffer.getvalue()
        ).decode("ascii")

        overlay_base64 = base64.b64encode(
            overlay_buffer.getvalue()
        ).decode("ascii")

        return {
            "project": "RETINA AI",
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(
                probabilities[predicted_index] * 100, 2
            ),
            "probabilities": {
                CLASS_NAMES[i]: round(
                    probabilities[i] * 100, 2
                )
                for i in range(NUM_CLASSES)
            },
            "gradcam": {
                "heatmap_png_base64": heatmap_base64,
                "overlay_png_base64": overlay_base64
            },
            "disclaimer": (
                "Grad-CAM visualizes image regions influencing the model's prediction. "
                "It does not confirm lesions or establish a clinical diagnosis. "
                "Academic research prototype only; not validated for clinical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Image explanation failed: {str(error)}"
        )
