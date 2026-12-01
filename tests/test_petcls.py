import numpy as np
import torch

from petcls.evaluate import most_confused
from petcls.gradcam import GradCAM
from petcls.train import build_model


def test_model_output_shape():
    model = build_model(37, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 37)


def test_gradcam_heatmap_is_normalized_and_image_sized():
    model = build_model(37, pretrained=False)
    heat, cls = GradCAM(model, model.layer4)(torch.randn(1, 3, 224, 224))
    assert heat.shape == (224, 224)
    assert 0 <= cls < 37
    assert float(heat.min()) >= 0 and float(heat.max()) <= 1 + 1e-6


def test_most_confused_ignores_diagonal():
    cm = np.array([[9, 3, 0], [1, 8, 0], [0, 5, 2]])
    pairs = most_confused(cm, ["a", "b", "c"], k=2)
    assert pairs == [{"true": "c", "predicted": "b", "count": 5}, {"true": "a", "predicted": "b", "count": 3}]
