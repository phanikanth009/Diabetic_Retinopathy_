
import torch

from src.models.efficientnet import create_efficientnet
from src.inference.predict import predict_image


def test_prediction_output_format(tmp_path):

    # Create a model
    model = create_efficientnet()
    model.eval()

    # Create a temporary RGB retinal image
    from PIL import Image

    image_path = tmp_path / "sample_retina.png"

    image = Image.new(
        "RGB",
        (224, 224),
        color=(120, 100, 90)
    )

    image.save(image_path)

    # Run prediction
    result = predict_image(model, image_path)

    # Verify prediction result
    assert "predicted_class" in result
    assert "confidence" in result
    assert "probabilities" in result

    # Verify predicted class
    valid_classes = [
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ]

    assert result["predicted_class"] in valid_classes

    # Verify confidence
    assert 0 <= result["confidence"] <= 100

    # Verify all five class probabilities
    assert len(result["probabilities"]) == 5

    assert abs(
        sum(result["probabilities"].values()) - 100
    ) < 0.1

