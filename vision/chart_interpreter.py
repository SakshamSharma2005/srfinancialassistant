"""
Chart Interpreter — Identifies chart types and extracts data points from chart images.

Uses a fine-tuned image classifier for chart type detection, and Donut model
for structured data extraction from chart pixels.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class ChartTypeClassifier(nn.Module):
    """Classifies chart images into types: Line, Bar, Candlestick, Pie, etc."""

    def __init__(self, num_classes: int = None, backbone: str = None):
        super().__init__()
        if num_classes is None:
            num_classes = config.MODELS["chart_classifier"]["num_classes"]
        if backbone is None:
            backbone = config.MODELS["chart_classifier"]["backbone"]

        import timm
        self.backbone = timm.create_model(
            backbone.split("/")[-1] if "/" in backbone else backbone,
            pretrained=True,
            num_classes=0,  # Remove classifier head
        )
        feat_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


class ChartDataExtractor:
    """
    Extracts structured data from chart images using the Donut model.
    Donut (Document Understanding Transformer) reads charts as images
    and outputs structured JSON with data points.
    """

    def __init__(self, model_name: str = None, device: torch.device = None):
        self.device = device or config.DEVICE
        if model_name is None:
            model_name = config.MODELS["chart_understanding"]["model"]

        self.model = None
        self.processor = None
        self.model_name = model_name

    def load_model(self):
        """Lazy-load the Donut model."""
        if self.model is not None:
            return

        try:
            from transformers import DonutProcessor, VisionEncoderDecoderModel

            logger.info(f"Loading Donut model: {self.model_name}")
            self.processor = DonutProcessor.from_pretrained(self.model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Donut model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Donut model: {e}")

    def extract(self, image: Image.Image, task_prompt: str = "<s_chart>") -> Dict[str, Any]:
        """Extract structured data from a chart image."""
        self.load_model()
        if self.model is None:
            return {"error": "Model not loaded"}

        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        decoder_input_ids = self.processor.tokenizer(
            task_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=config.MODELS["chart_understanding"]["max_length"],
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                num_beams=4,
            )

        decoded = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
        return {"raw_output": decoded, "task_prompt": task_prompt}


class ChartInterpreter:
    """
    Main chart interpretation pipeline:
    1. Classify chart type (Line, Bar, Candlestick, etc.)
    2. Extract data points from chart pixels
    3. Return structured analysis
    """

    def __init__(self, device: torch.device = None):
        self.device = device or config.DEVICE
        self.classifier = None
        self.extractor = ChartDataExtractor(device=self.device)
        self.transform = self._get_transform()

    def _get_transform(self):
        from torchvision import transforms
        img_size = config.MODELS["chart_classifier"]["img_size"]
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_classifier(self, weights_path: Optional[Path] = None):
        """Load the chart type classifier."""
        self.classifier = ChartTypeClassifier()
        if weights_path and weights_path.exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.classifier.load_state_dict(state)
            logger.info(f"Loaded classifier weights from {weights_path}")
        self.classifier.to(self.device)
        self.classifier.eval()

    def classify_chart(self, image: Image.Image) -> Dict[str, Any]:
        """Classify the type of chart in an image."""
        if self.classifier is None:
            self.load_classifier()

        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.classifier(img_tensor)
            probs = F.softmax(logits, dim=-1)[0]
            pred_idx = probs.argmax().item()
            confidence = probs[pred_idx].item()

        chart_type = config.CHART_TYPES[pred_idx] if pred_idx < len(config.CHART_TYPES) else "unknown"

        return {
            "chart_type": chart_type,
            "confidence": confidence,
            "all_probabilities": {
                config.CHART_TYPES[i]: probs[i].item()
                for i in range(min(len(probs), len(config.CHART_TYPES)))
            },
        }

    def extract_data(self, image: Image.Image) -> Dict[str, Any]:
        """Extract structured data from a chart image."""
        return self.extractor.extract(image)

    def interpret(self, image: Image.Image) -> Dict[str, Any]:
        """Full chart interpretation: classify + extract data."""
        classification = self.classify_chart(image)
        extraction = self.extract_data(image)

        return {
            "classification": classification,
            "extraction": extraction,
            "summary": (
                f"Detected {classification['chart_type']} chart "
                f"with {classification['confidence']:.1%} confidence"
            ),
        }

    def interpret_batch(self, images: List[Image.Image]) -> List[Dict[str, Any]]:
        """Interpret multiple chart images."""
        return [self.interpret(img) for img in images]
