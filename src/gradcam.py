"""Grad-CAM implementation for TB classifier explainability."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None

        self._disable_inplace_relu(self.model)
        self._register_hooks()

    @staticmethod
    def _disable_inplace_relu(module: torch.nn.Module) -> None:
        """Disable in-place ReLU to avoid autograd hook conflicts in Grad-CAM."""
        for child in module.modules():
            if isinstance(child, torch.nn.ReLU):
                child.inplace = False

    def _register_hooks(self) -> None:
        def forward_hook(_, __, output):
            self.activations = output

        self.target_layer.register_forward_hook(forward_hook)

    def __call__(self, input_tensor: torch.Tensor) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, 0]
        if self.activations is None:
            raise RuntimeError("Grad-CAM forward hook did not capture activations.")

        gradients = torch.autograd.grad(
            outputs=score,
            inputs=self.activations,
            grad_outputs=torch.ones_like(score),
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture gradients/activations.")

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1)
        cam = torch.relu(cam)

        cam_np = cam[0].detach().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np


def overlay_heatmap_on_image(image_rgb: np.ndarray, cam_map: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h))
    heatmap = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(image_rgb, 1 - alpha, heatmap, alpha, 0)
    return overlay


def save_gradcam_visualization(original_rgb: np.ndarray, cam_map: np.ndarray, out_path: str | Path) -> None:
    out = overlay_heatmap_on_image(original_rgb, cam_map)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
