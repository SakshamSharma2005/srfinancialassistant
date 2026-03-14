"""
Visual Grounding — Explainability through heatmaps and bounding boxes.

Shows exactly WHICH parts of charts/documents triggered the model's decisions,
using GradCAM, attention visualization, and overlay annotations.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class VisualGrounding:
    """
    Generates visual explanations for model decisions:
    - GradCAM heatmaps showing which regions influenced the prediction
    - Bounding box annotations on detected patterns
    - Attention visualization from transformer models
    """

    def __init__(self, device: torch.device = None):
        self.device = device or config.DEVICE

    def generate_gradcam(
        self,
        model: nn.Module,
        image_tensor: torch.Tensor,
        target_layer: nn.Module,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap for a given model prediction.

        Args:
            model: The classification model
            image_tensor: Preprocessed image tensor [1, C, H, W]
            target_layer: The convolutional layer to visualize
            target_class: Class index (None = predicted class)

        Returns:
            Heatmap as numpy array [H, W] with values in [0, 1]
        """
        model.eval()
        activations = []
        gradients = []

        # Register hooks
        def forward_hook(module, input, output):
            activations.append(output.detach())

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0].detach())

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            image_tensor = image_tensor.to(self.device)
            image_tensor.requires_grad_(True)

            output = model(image_tensor)

            if target_class is None:
                target_class = output.argmax(dim=-1).item()

            model.zero_grad()
            one_hot = torch.zeros_like(output)
            one_hot[0, target_class] = 1.0
            output.backward(gradient=one_hot)

            # Compute GradCAM
            act = activations[0]  # [1, C, h, w]
            grad = gradients[0]   # [1, C, h, w]

            # Global average pooling of gradients
            weights = grad.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

            # Weighted combination of activations
            cam = (weights * act).sum(dim=1, keepdim=True)  # [1, 1, h, w]
            cam = torch.relu(cam)

            # Normalize
            cam = cam.squeeze().cpu().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()

            return cam

        finally:
            fwd_handle.remove()
            bwd_handle.remove()

    def overlay_heatmap(
        self,
        image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: str = "jet",
    ) -> Image.Image:
        """Overlay a GradCAM heatmap on the original image."""
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        # Resize heatmap to match image
        from PIL import Image as PILImage
        heatmap_resized = np.array(
            PILImage.fromarray((heatmap * 255).astype(np.uint8)).resize(
                image.size, resample=PILImage.BILINEAR
            )
        ) / 255.0

        # Apply colormap
        cmap = cm.get_cmap(colormap)
        colored_heatmap = cmap(heatmap_resized)[:, :, :3]  # Drop alpha
        colored_heatmap = (colored_heatmap * 255).astype(np.uint8)

        # Overlay
        img_array = np.array(image.convert("RGB"))
        overlay = (img_array * (1 - alpha) + colored_heatmap * alpha).astype(np.uint8)

        return Image.fromarray(overlay)

    def draw_pattern_annotations(
        self,
        image: Image.Image,
        patterns: List[Dict[str, Any]],
        show_confidence: bool = True,
    ) -> Image.Image:
        """
        Draw bounding boxes and labels on chart image for detected patterns.
        """
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        # Color mapping for signals
        signal_colors = {
            "bullish": "#00CC00",
            "strong_bullish": "#006600",
            "bearish": "#CC0000",
            "strong_bearish": "#660000",
            "neutral": "#CCCC00",
            "reversal": "#FF6600",
            "continuation": "#0066CC",
            "unknown": "#999999",
        }

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
            small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        except Exception:
            font = ImageFont.load_default()
            small_font = font

        for pattern in patterns:
            bbox = pattern["bbox"]
            signal = pattern.get("signal", "unknown")
            color = signal_colors.get(signal, "#999999")

            # Draw bounding box
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Draw label
            label = pattern["pattern"]
            if show_confidence:
                label += f" ({pattern.get('pattern_confidence', 0):.0%})"

            # Label background
            text_bbox = draw.textbbox((x1, y1 - 20), label, font=font)
            draw.rectangle(text_bbox, fill=color)
            draw.text((x1, y1 - 20), label, fill="white", font=font)

            # Signal indicator
            signal_label = f"[{signal.upper()}]"
            draw.text((x1, y2 + 5), signal_label, fill=color, font=small_font)

        return annotated

    def create_analysis_visualization(
        self,
        image: Image.Image,
        analysis_result: Dict[str, Any],
        heatmap: Optional[np.ndarray] = None,
    ) -> Image.Image:
        """
        Create a comprehensive visualization combining:
        - Original chart
        - GradCAM heatmap overlay
        - Pattern bounding boxes
        - Summary text
        """
        width, height = image.size

        # Create canvas (wider to add analysis panel)
        panel_width = 350
        canvas = Image.new("RGB", (width + panel_width, height), "white")

        # Left side: annotated chart
        if "patterns" in analysis_result and analysis_result["patterns"]:
            chart_annotated = self.draw_pattern_annotations(image, analysis_result["patterns"])
        else:
            chart_annotated = image.copy()

        if heatmap is not None:
            chart_annotated = self.overlay_heatmap(chart_annotated, heatmap, alpha=0.3)

        canvas.paste(chart_annotated, (0, 0))

        # Right side: analysis panel
        draw = ImageDraw.Draw(canvas)
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
            body_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except Exception:
            title_font = ImageFont.load_default()
            body_font = title_font

        x_offset = width + 15
        y_pos = 20

        # Title
        draw.text((x_offset, y_pos), "VISION-AGENT ANALYSIS", fill="#333333", font=title_font)
        y_pos += 35
        draw.line([(x_offset, y_pos), (x_offset + panel_width - 30, y_pos)], fill="#CCCCCC", width=2)
        y_pos += 15

        # Overall signal
        signal = analysis_result.get("overall_signal", "N/A")
        signal_color = {
            "bullish": "#00AA00", "bearish": "#AA0000", "neutral": "#AA8800",
        }.get(signal, "#666666")
        draw.text((x_offset, y_pos), f"Signal: {signal.upper()}", fill=signal_color, font=title_font)
        y_pos += 30

        # Confidence
        conf = analysis_result.get("confidence", 0)
        draw.text((x_offset, y_pos), f"Confidence: {conf:.1%}", fill="#333333", font=body_font)
        y_pos += 25

        # Patterns detected
        patterns = analysis_result.get("patterns", [])
        draw.text((x_offset, y_pos), f"Patterns Found: {len(patterns)}", fill="#333333", font=body_font)
        y_pos += 25

        for p in patterns[:8]:  # Show top 8 patterns
            pname = p.get("pattern", "Unknown")
            pconf = p.get("pattern_confidence", 0)
            psignal = p.get("signal", "")
            draw.text((x_offset + 10, y_pos), f"• {pname} ({pconf:.0%}) [{psignal}]", fill="#555555", font=body_font)
            y_pos += 20

        y_pos += 15
        draw.line([(x_offset, y_pos), (x_offset + panel_width - 30, y_pos)], fill="#CCCCCC", width=2)
        y_pos += 15

        # Recommendation
        rec = analysis_result.get("recommendation", "No recommendation available.")
        # Word-wrap recommendation
        words = rec.split()
        line = ""
        for word in words:
            test = line + " " + word if line else word
            bbox = draw.textbbox((0, 0), test, font=body_font)
            if bbox[2] - bbox[0] > panel_width - 40:
                draw.text((x_offset, y_pos), line, fill="#333333", font=body_font)
                y_pos += 18
                line = word
            else:
                line = test
        if line:
            draw.text((x_offset, y_pos), line, fill="#333333", font=body_font)

        return canvas

    def save_visualization(self, image: Image.Image, path: Path):
        """Save visualization to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(str(path), quality=95)
        logger.info(f"Visualization saved to {path}")
