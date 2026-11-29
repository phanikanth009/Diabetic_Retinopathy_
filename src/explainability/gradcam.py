from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def generate_gradcam(
    model: torch.nn.Module,
    image: Image.Image,
    target_class: Optional[int] = None,
    alpha: float = 0.40
) -> dict:
    """
    Generate a Grad-CAM heatmap and overlay for an EfficientNet model.

    Args:
        model: Loaded five-class EfficientNet-B0 model.
        image: Original PIL retinal image.
        target_class: Class index to explain. Defaults to predicted class.
        alpha: Heatmap overlay opacity.

    Returns:
        Dictionary containing predicted class, probabilities,
        grayscale heatmap, colored heatmap, and overlay image.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image.")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if not hasattr(model, "features"):
        raise ValueError("Expected an EfficientNet model.")

    original_rgb = np.asarray(
        image.convert("RGB")
    ).copy()

    height, width = original_rgb.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Input image is empty.")

    device = next(model.parameters()).device

    input_tensor = PREPROCESS(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    target_layer = model.features[-1]
    captured = {}

    def forward_hook(module, inputs, output):
        captured["activations"] = output

    was_training = model.training
    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()

        with torch.enable_grad():
            logits = model(input_tensor)

            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError(
                    "Expected model output with shape (1, num_classes)."
                )

            activations = captured.get("activations")

            if activations is None:
                raise RuntimeError(
                    "Could not capture target-layer activations."
                )

            if not activations.requires_grad:
                raise RuntimeError(
                    "Target-layer activations do not support gradients."
                )

            probabilities = torch.softmax(logits, dim=1)[0]

            predicted_class = int(
                torch.argmax(probabilities).item()
            )

            if target_class is None:
                target_class = predicted_class

            if not isinstance(target_class, int):
                raise TypeError("target_class must be an integer.")

            if not 0 <= target_class < logits.shape[1]:
                raise ValueError("Invalid target class index.")

            score = logits[0, target_class]

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=activations,
                retain_graph=False,
                create_graph=False
            )[0]

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.relu(
                (weights * activations).sum(dim=1)
            )[0]

            cam_min = cam.min()
            cam_max = cam.max()

            cam = (cam - cam_min) / (
                cam_max - cam_min + 1e-8
            )

            heatmap = cam.detach().cpu().numpy()

            probability_values = (
                probabilities.detach().cpu().numpy().tolist()
            )

    finally:
        hook.remove()
        model.train(was_training)

    heatmap = cv2.resize(
        heatmap,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    heatmap_uint8 = np.uint8(
        np.clip(heatmap, 0.0, 1.0) * 255
    )

    colored_bgr = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_rgb = cv2.cvtColor(
        colored_bgr,
        cv2.COLOR_BGR2RGB
    )

    overlay_rgb = cv2.addWeighted(
        original_rgb,
        1.0 - alpha,
        colored_rgb,
        alpha,
        0
    )

    return {
        "predicted_class_index": predicted_class,
        "target_class_index": target_class,
        "probabilities": probability_values,
        "heatmap": heatmap_uint8,
        "colored_heatmap": Image.fromarray(colored_rgb),
        "overlay": Image.fromarray(overlay_rgb)
    }
