"""
OCR Engine — Extracts text from financial documents, charts, and reports.

Combines EasyOCR for general text detection with TrOCR for high-accuracy
recognition of printed financial data (numbers, tables, labels).
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class OCREngine:
    """
    Multi-engine OCR for financial documents:
    - EasyOCR: Fast general-purpose text detection + recognition
    - TrOCR: High-accuracy transformer-based OCR for printed text
    """

    def __init__(self, device: torch.device = None):
        self.device = device or config.DEVICE
        self.easyocr_reader = None
        self.trocr_model = None
        self.trocr_processor = None

    def _load_easyocr(self):
        """Lazy-load EasyOCR reader."""
        if self.easyocr_reader is not None:
            return

        try:
            import easyocr
            languages = config.MODELS["ocr_engine"]["languages"]
            gpu = self.device.type == "cuda"
            self.easyocr_reader = easyocr.Reader(languages, gpu=gpu)
            logger.info("EasyOCR loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load EasyOCR: {e}")

    def _load_trocr(self):
        """Lazy-load TrOCR model."""
        if self.trocr_model is not None:
            return

        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            model_name = config.MODELS["ocr_engine"]["model"]
            logger.info(f"Loading TrOCR: {model_name}")
            self.trocr_processor = TrOCRProcessor.from_pretrained(model_name)
            self.trocr_model = VisionEncoderDecoderModel.from_pretrained(model_name)
            self.trocr_model.to(self.device)
            self.trocr_model.eval()
            logger.info("TrOCR loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load TrOCR: {e}")

    def extract_text_easyocr(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Extract text using EasyOCR.
        Returns list of detections with bounding boxes, text, and confidence.
        """
        self._load_easyocr()
        if self.easyocr_reader is None:
            return []

        img_array = np.array(image)
        results = self.easyocr_reader.readtext(img_array)

        detections = []
        for bbox, text, confidence in results:
            # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            x_coords = [p[0] for p in bbox]
            y_coords = [p[1] for p in bbox]
            detections.append({
                "text": text,
                "confidence": float(confidence),
                "bbox": {
                    "x_min": min(x_coords),
                    "y_min": min(y_coords),
                    "x_max": max(x_coords),
                    "y_max": max(y_coords),
                },
                "polygon": bbox,
            })

        return detections

    def extract_text_trocr(self, image: Image.Image) -> str:
        """Extract text using TrOCR (best for single-line text regions)."""
        self._load_trocr()
        if self.trocr_model is None:
            return ""

        pixel_values = self.trocr_processor(
            images=image, return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.trocr_model.generate(pixel_values, max_length=64)

        text = self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return text.strip()

    def extract_all(self, image: Image.Image) -> Dict[str, Any]:
        """
        Full OCR pipeline combining EasyOCR (detection) and TrOCR (refined recognition).
        """
        # Stage 1: EasyOCR for fast detection + initial recognition
        easyocr_results = self.extract_text_easyocr(image)

        # Stage 2: For high-confidence regions, use TrOCR for refined reading
        refined_results = []
        for det in easyocr_results:
            bbox = det["bbox"]
            crop = image.crop((
                int(bbox["x_min"]), int(bbox["y_min"]),
                int(bbox["x_max"]), int(bbox["y_max"]),
            ))

            # Use TrOCR for numeric-heavy text (financial data)
            if self._looks_numeric(det["text"]) or det["confidence"] < 0.8:
                trocr_text = self.extract_text_trocr(crop)
                if trocr_text:
                    det["text_refined"] = trocr_text
                    det["engine"] = "trocr"
                else:
                    det["text_refined"] = det["text"]
                    det["engine"] = "easyocr"
            else:
                det["text_refined"] = det["text"]
                det["engine"] = "easyocr"

            refined_results.append(det)

        # Assemble full text
        full_text = " ".join(r["text_refined"] for r in refined_results)

        return {
            "detections": refined_results,
            "full_text": full_text,
            "num_detections": len(refined_results),
        }

    def extract_numbers(self, image: Image.Image) -> List[Dict[str, Any]]:
        """Extract only numeric values from an image (financial data focus)."""
        results = self.extract_all(image)
        numbers = []
        for det in results["detections"]:
            text = det["text_refined"]
            parsed = self._parse_number(text)
            if parsed is not None:
                numbers.append({
                    "value": parsed,
                    "raw_text": text,
                    "bbox": det["bbox"],
                    "confidence": det["confidence"],
                })
        return numbers

    def extract_from_pdf(self, pdf_path: Path, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Extract text from PDF pages using OCR."""
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(str(pdf_path), dpi=200)
            if pages:
                images = [images[p] for p in pages if p < len(images)]

            results = []
            for i, img in enumerate(images):
                page_result = self.extract_all(img)
                page_result["page_number"] = i + 1
                results.append(page_result)

            return results
        except Exception as e:
            logger.error(f"PDF OCR failed: {e}")
            return []

    @staticmethod
    def _looks_numeric(text: str) -> bool:
        """Check if text likely contains a number."""
        import re
        # Match financial number patterns: 1,234.56 or (1,234) or -5.6% or $1M
        return bool(re.search(r'[\d,]+\.?\d*[%MBKmk]?|\(\d', text))

    @staticmethod
    def _parse_number(text: str) -> Optional[float]:
        """Parse a financial number string into a float."""
        import re
        text = text.strip()

        # Handle parenthetical negatives: (1,234) -> -1234
        if text.startswith("(") and text.endswith(")"):
            text = "-" + text[1:-1]

        # Remove currency symbols and commas
        text = re.sub(r'[$€£₹,]', '', text)

        # Handle suffixes: K, M, B
        multiplier = 1.0
        if text.endswith(("K", "k")):
            multiplier = 1e3
            text = text[:-1]
        elif text.endswith(("M", "m")):
            multiplier = 1e6
            text = text[:-1]
        elif text.endswith(("B", "b")):
            multiplier = 1e9
            text = text[:-1]
        elif text.endswith("%"):
            text = text[:-1]
            multiplier = 0.01

        try:
            return float(text) * multiplier
        except ValueError:
            return None
