"""Grad-CAM, written out by hand so it's clear what it does.

Idea: take the last convolutional block, look at how much each of its feature maps
pushed the score of the predicted class up (the average gradient), and add the maps
together with those weights. Bright areas = the parts of the photo that mattered.
"""

import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model.eval()
        self.activations = self.gradients = None
        layer.register_forward_hook(self._save_activation)
        layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, image: torch.Tensor, class_idx: int | None = None):
        """image: (1, 3, H, W). Returns (heatmap in [0, 1] of shape (H, W), class index)."""
        logits = self.model(image)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1))
        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # (1, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return cam / (cam.max() + 1e-8), class_idx
