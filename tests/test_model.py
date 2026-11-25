
import torch

from src.models.efficientnet import create_efficientnet


def test_efficientnet_architecture():

    model = create_efficientnet()

    # Verify model architecture
    assert model.__class__.__name__ == "EfficientNet"

    # Verify five-class output layer
    assert model.classifier[1].out_features == 5

    # Verify model produces five outputs
    model.eval()

    sample_input = torch.randn(1, 3, 224, 224)

    with torch.inference_mode():
        output = model(sample_input)

    assert output.shape == (1, 5)

    # Verify output contains valid numerical values
    assert torch.isfinite(output).all()


def test_model_parameter_count():

    model = create_efficientnet()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert total_parameters > 0
