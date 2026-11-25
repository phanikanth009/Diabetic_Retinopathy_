
import torch
import torchvision.transforms as transforms
from PIL import Image


CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

DEVICE = torch.device("cpu")

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(model, image_path, device=DEVICE):

    image = Image.open(image_path).convert("RGB")

    image_tensor = PREPROCESS(image).unsqueeze(0).to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index]) * 100, 2
        ),
        "probabilities": {
            CLASS_NAMES[i]: round(
                float(probabilities[i]) * 100, 2
            )
            for i in range(len(CLASS_NAMES))
        }
    }
