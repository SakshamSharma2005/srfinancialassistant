"""
Layout Parser — Understands spatial relationships in financial documents.

Uses LayoutLMv3 to parse annual reports, balance sheets, and income statements,
mapping data values to their correct row/column headers.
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


class FinancialLayoutParser:
    """
    Parses financial document layouts to understand:
    - Table structure (rows, columns, headers)
    - Data-header relationships ("Operating Profit" belongs to "2023" column)
    - Section boundaries (Income Statement vs Balance Sheet)
    """

    FINANCIAL_SECTIONS = [
        "Income Statement", "Balance Sheet", "Cash Flow Statement",
        "Notes to Financial Statements", "Auditor's Report",
        "Management Discussion", "Shareholder Information",
    ]

    def __init__(self, device: torch.device = None):
        self.device = device or config.DEVICE
        self.model = None
        self.processor = None
        self.ocr_engine = None

    def _load_model(self):
        """Lazy-load LayoutLMv3."""
        if self.model is not None:
            return

        try:
            from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

            model_name = config.MODELS["layout_parser"]["model"]
            logger.info(f"Loading LayoutLMv3: {model_name}")
            self.processor = LayoutLMv3Processor.from_pretrained(
                model_name, apply_ocr=True
            )
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("LayoutLMv3 loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load LayoutLMv3: {e}")

    def parse_document_page(self, image: Image.Image) -> Dict[str, Any]:
        """
        Parse a single page of a financial document.
        Returns structured data with text, positions, and semantic labels.
        """
        self._load_model()
        if self.model is None:
            return self._fallback_parse(image)

        try:
            encoding = self.processor(
                image,
                return_tensors="pt",
                max_length=config.MODELS["layout_parser"]["max_seq_length"],
                truncation=True,
                padding="max_length",
            )

            # Move to device
            for key in encoding:
                if isinstance(encoding[key], torch.Tensor):
                    encoding[key] = encoding[key].to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoding)

            # Extract predictions
            predictions = outputs.logits.argmax(-1).squeeze().cpu().numpy()

            # Decode tokens back to words using the processor's OCR results
            try:
                decoded_words = self.processor.tokenizer.batch_decode(
                    encoding["input_ids"].squeeze().tolist(),
                    skip_special_tokens=True,
                )
                # Filter out empty/padding tokens
                word_preds = [
                    {"token": w, "label_id": int(p)}
                    for w, p in zip(decoded_words, predictions)
                    if w.strip()
                ]
            except Exception:
                word_preds = []

            # Also run fallback OCR to get full_text and tables for downstream
            fallback = self._fallback_parse(image)
            fallback["predictions"] = predictions.tolist()
            fallback["num_tokens"] = len(predictions)
            fallback["word_predictions"] = word_preds[:50]
            fallback["model"] = "layoutlmv3+ocr"
            return fallback

        except Exception as e:
            logger.warning(f"LayoutLMv3 parsing failed: {e}, using fallback")
            return self._fallback_parse(image)

    def _fallback_parse(self, image: Image.Image) -> Dict[str, Any]:
        """Fallback parsing using OCR engine when LayoutLMv3 is unavailable."""
        if self.ocr_engine is None:
            from .ocr_engine import OCREngine
            self.ocr_engine = OCREngine(device=self.device)

        ocr_result = self.ocr_engine.extract_all(image)
        detections = ocr_result["detections"]

        # Group detections into rows based on y-coordinate proximity
        rows = self._group_into_rows(detections)

        # Identify table structure
        tables = self._extract_tables(rows)

        return {
            "raw_detections": len(detections),
            "rows": len(rows),
            "tables": tables,
            "full_text": ocr_result["full_text"],
            "model": "fallback_ocr",
        }

    def _group_into_rows(self, detections: List[Dict], y_tolerance: float = 15) -> List[List[Dict]]:
        """Group OCR detections into rows based on y-coordinate proximity."""
        if not detections:
            return []

        sorted_dets = sorted(detections, key=lambda d: d["bbox"]["y_min"])
        rows = []
        current_row = [sorted_dets[0]]
        current_y = sorted_dets[0]["bbox"]["y_min"]

        for det in sorted_dets[1:]:
            if abs(det["bbox"]["y_min"] - current_y) <= y_tolerance:
                current_row.append(det)
            else:
                # Sort row by x-coordinate (left to right)
                current_row.sort(key=lambda d: d["bbox"]["x_min"])
                rows.append(current_row)
                current_row = [det]
                current_y = det["bbox"]["y_min"]

        if current_row:
            current_row.sort(key=lambda d: d["bbox"]["x_min"])
            rows.append(current_row)

        return rows

    def _extract_tables(self, rows: List[List[Dict]]) -> List[Dict[str, Any]]:
        """Extract table structures from grouped rows."""
        tables = []
        current_table = {"headers": [], "data_rows": [], "start_row": 0}
        in_table = False

        for i, row in enumerate(rows):
            # Heuristic: rows with 3+ aligned elements suggest table structure
            if len(row) >= 3:
                if not in_table:
                    in_table = True
                    current_table = {
                        "headers": [d["text_refined"] if "text_refined" in d else d["text"] for d in row],
                        "data_rows": [],
                        "start_row": i,
                    }
                else:
                    current_table["data_rows"].append(
                        [d["text_refined"] if "text_refined" in d else d["text"] for d in row]
                    )
            else:
                if in_table and current_table["data_rows"]:
                    tables.append(current_table)
                in_table = False

        if in_table and current_table["data_rows"]:
            tables.append(current_table)

        return tables

    def parse_annual_report(self, pdf_path: Path) -> Dict[str, Any]:
        """Parse a full annual report PDF."""
        try:
            from pdf2image import convert_from_path

            logger.info(f"Parsing annual report: {pdf_path}")
            images = convert_from_path(str(pdf_path), dpi=200)

            pages = []
            all_tables = []

            for i, img in enumerate(images):
                page_result = self.parse_document_page(img)
                page_result["page_number"] = i + 1
                pages.append(page_result)

                if "tables" in page_result:
                    for table in page_result["tables"]:
                        table["page"] = i + 1
                        all_tables.append(table)

            # Identify key financial sections
            sections = self._identify_sections(pages)

            return {
                "total_pages": len(images),
                "pages": pages,
                "tables": all_tables,
                "sections": sections,
                "file": str(pdf_path),
            }

        except Exception as e:
            logger.error(f"Failed to parse annual report: {e}")
            return {"error": str(e)}

    def _identify_sections(self, pages: List[Dict]) -> List[Dict[str, Any]]:
        """Identify major financial sections across pages."""
        sections = []
        for page in pages:
            text = page.get("full_text", "")
            for section_name in self.FINANCIAL_SECTIONS:
                if section_name.lower() in text.lower():
                    sections.append({
                        "name": section_name,
                        "page": page.get("page_number", 0),
                    })
        return sections

    def extract_financial_table(self, image: Image.Image, table_type: str = "income_statement") -> Dict[str, Any]:
        """
        Extract a specific type of financial table from a document image.
        Maps row labels to column values using spatial layout analysis.
        """
        parsed = self.parse_document_page(image)

        if "tables" not in parsed or not parsed["tables"]:
            return {"error": "No tables found", "raw": parsed}

        # Find the most relevant table
        best_table = parsed["tables"][0]  # Take largest table as default

        # Convert to structured format
        result = {"headers": best_table["headers"], "rows": {}}
        for data_row in best_table["data_rows"]:
            if data_row:
                row_label = data_row[0]
                row_values = data_row[1:] if len(data_row) > 1 else []
                result["rows"][row_label] = row_values

        return result
