"""
Candlestick Pattern Detector — Detects and classifies candlestick patterns in chart images.

Uses YOLOv8 for object detection of individual patterns, plus a classification
head for pattern-level identification (Hammer, Doji, Engulfing, etc.).
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class CandlestickPatternClassifier(nn.Module):
    """Classifies candlestick pattern images into 21+ pattern types."""

    def __init__(self, num_classes: int = None):
        super().__init__()
        if num_classes is None:
            num_classes = len(config.MODELS["candlestick_detector"]["patterns"])

        import timm
        self.backbone = timm.create_model("efficientnet_b3", pretrained=True, num_classes=0)
        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.4),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


class CandlestickPatternDetector:
    """
    Full candlestick pattern detection pipeline:
    1. YOLOv8 detects pattern regions in chart images
    2. Classifier identifies which pattern (Hammer, Doji, etc.)
    3. Returns bounding boxes + pattern labels + confidence scores
    """

    PATTERN_SIGNALS = {
        "Doji": "neutral",
        "Hammer": "bullish",
        "Inverted_Hammer": "bullish",
        "Bullish_Engulfing": "bullish",
        "Bearish_Engulfing": "bearish",
        "Morning_Star": "bullish",
        "Evening_Star": "bearish",
        "Three_White_Soldiers": "strong_bullish",
        "Three_Black_Crows": "strong_bearish",
        "Shooting_Star": "bearish",
        "Hanging_Man": "bearish",
        "Piercing_Line": "bullish",
        "Dark_Cloud_Cover": "bearish",
        "Spinning_Top": "neutral",
        "Marubozu": "continuation",
        "Harami": "reversal",
        "Tweezer_Top": "bearish",
        "Tweezer_Bottom": "bullish",
        "Head_Shoulders": "bearish",
        "Double_Top": "bearish",
        "Double_Bottom": "bullish",
        # Merged super-classes
        "Bullish": "bullish",
        "Bearish": "bearish",
        "Neutral": "neutral",
        "Reversal": "reversal",
        "Continuation": "continuation",
    }

    def __init__(self, device: torch.device = None):
        self.device = device or config.DEVICE
        self.yolo_model = None
        self.classifier = None
        self._patterns = config.MODELS["candlestick_detector"]["patterns"]

    def load_yolo(self, weights_path: Optional[Path] = None):
        """Load YOLOv8 model for pattern region detection."""
        try:
            from ultralytics import YOLO

            if weights_path and weights_path.exists():
                self.yolo_model = YOLO(str(weights_path))
                logger.info(f"Loaded YOLO weights from {weights_path}")
            else:
                # Start with pretrained YOLOv8 medium
                self.yolo_model = YOLO("yolov8m.pt")
                logger.info("Loaded pretrained YOLOv8m (needs fine-tuning for candlestick patterns)")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")

    def load_classifier(self, weights_path: Optional[Path] = None):
        """Load the pattern classifier."""
        self.classifier = CandlestickPatternClassifier()
        if weights_path and weights_path.exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.classifier.load_state_dict(state)
            logger.info(f"Loaded classifier weights from {weights_path}")
        self.classifier.to(self.device)
        self.classifier.eval()

    def _get_transform(self):
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def detect_patterns(self, image: Image.Image, conf_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """
        Detect candlestick patterns in a chart image.
        Returns list of detected patterns with bounding boxes and classifications.
        """
        if self.yolo_model is None:
            self.load_yolo()

        results = []

        if self.yolo_model is not None:
            # Run YOLO detection
            yolo_results = self.yolo_model(
                np.array(image),
                conf=conf_threshold,
                verbose=False,
            )

            for result in yolo_results:
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].item()
                        cls_id = int(box.cls[0].item())

                        # Crop pattern region for classification
                        crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
                        pattern_info = self._classify_pattern(crop)

                        results.append({
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "detection_confidence": conf,
                            "pattern": pattern_info["pattern"],
                            "pattern_confidence": pattern_info["confidence"],
                            "signal": self.PATTERN_SIGNALS.get(pattern_info["pattern"], "unknown"),
                            "yolo_class": cls_id,
                        })

        return results

    def _classify_pattern(self, crop: Image.Image) -> Dict[str, Any]:
        """Classify a cropped candlestick pattern image."""
        if self.classifier is None:
            self.load_classifier()

        transform = self._get_transform()
        img_tensor = transform(crop).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.classifier(img_tensor)
            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = probs.argmax().item()
            confidence = probs[pred_idx].item()

        pattern_name = self._patterns[pred_idx] if pred_idx < len(self._patterns) else "Unknown"

        return {
            "pattern": pattern_name,
            "confidence": confidence,
            "top_3": [
                {"pattern": self._patterns[i], "confidence": probs[i].item()}
                for i in probs.argsort(descending=True)[:3].cpu().numpy()
                if i < len(self._patterns)
            ],
        }

    def analyze_chart(self, image: Image.Image) -> Dict[str, Any]:
        """
        Full analysis of a candlestick chart image:
        - Detect all patterns
        - Determine overall signal (bullish/bearish/neutral)
        - Provide confidence-weighted recommendation
        """
        patterns = self.detect_patterns(image)

        if not patterns:
            return {
                "patterns_detected": 0,
                "patterns": [],
                "overall_signal": "no_pattern",
                "confidence": 0.0,
                "recommendation": "No clear patterns detected. Monitor for formation.",
            }

        # Aggregate signals
        signal_scores = {"bullish": 0.0, "bearish": 0.0, "neutral": 0.0}
        for p in patterns:
            signal = p["signal"]
            weight = p["pattern_confidence"] * p["detection_confidence"]
            if signal in ("bullish", "strong_bullish"):
                signal_scores["bullish"] += weight * (2.0 if "strong" in signal else 1.0)
            elif signal in ("bearish", "strong_bearish"):
                signal_scores["bearish"] += weight * (2.0 if "strong" in signal else 1.0)
            else:
                signal_scores["neutral"] += weight

        total = sum(signal_scores.values()) or 1.0
        dominant_signal = max(signal_scores, key=signal_scores.get)
        confidence = signal_scores[dominant_signal] / total

        recommendations = {
            "bullish": f"Bullish patterns detected ({confidence:.0%} confidence). Consider long positions.",
            "bearish": f"Bearish patterns detected ({confidence:.0%} confidence). Consider short/defensive positions.",
            "neutral": f"Mixed/neutral patterns ({confidence:.0%} confidence). Wait for clearer signals.",
        }

        return {
            "patterns_detected": len(patterns),
            "patterns": patterns,
            "overall_signal": dominant_signal,
            "signal_scores": signal_scores,
            "confidence": confidence,
            "recommendation": recommendations[dominant_signal],
        }

    def train_on_roboflow(self, data_yaml: str, epochs: int = 100):
        """Fine-tune YOLOv8 on Roboflow annotated candlestick data."""
        if self.yolo_model is None:
            self.load_yolo()

        logger.info(f"Training YOLO on {data_yaml} for {epochs} epochs")
        results = self.yolo_model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=config.MODELS["candlestick_detector"]["img_size"],
            batch=config.TRAINING["batch_size"],
            device=str(self.device),
            project=str(config.OUTPUT_DIR / "yolo_training"),
            name="candlestick_detector",
        )
        return results
