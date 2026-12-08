"""Metric depth wrapper for Depth-Anything-V2-Metric-Indoor-Small-hf."""
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


class MetricDepth:
    """Fixed-size Torch metric depth predictor for reproducible latency benchmarks."""

    def __init__(self, device="cpu", size=280):
        assert size % 14 == 0, "size must be a multiple of 14"
        self.device = device
        self.size = size
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device).eval()
        assert self.model.config.depth_estimation_type == "metric"

    def prepare(self, rgb):
        """Resize RGB to (size, size) and normalize."""
        img = Image.fromarray(rgb).resize((self.size, self.size))
        return self.processor(images=img, do_resize=False, return_tensors="pt")["pixel_values"]

    def predict(self, rgb):
        """Predict metric depth (metres) resized back to input HxW."""
        px = self.prepare(rgb).to(self.device)
        with torch.inference_mode():
            z = self.model(pixel_values=px).predicted_depth
            z = torch.nn.functional.interpolate(
                z[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=False
            )[0, 0]
        return z.float().cpu().numpy()
