"""
Fundamental Analyst Agent — Analyzes financial statements, calculates ratios,
and evaluates company health from fundamental data.

This agent reads financial reports (via OCR/Layout Parser), fetches data from
SEC EDGAR / yfinance, and provides a fundamental assessment.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from .base_agent import BaseAgent, AgentReport

logger = logging.getLogger(__name__)


class FundamentalAnalystAgent(BaseAgent):
    """
    The Fundamental Analyst — Expert in financial statement analysis.

    Capabilities:
    - Financial ratio computation (P/E, ROE, Debt/Equity, etc.)
    - Growth trend analysis
    - Annual report parsing via OCR + Layout analysis
    - Scoring against sector benchmarks
    - SEC EDGAR data integration
    """

    def __init__(self):
        super().__init__(
            name="Fundamental Analyst",
            role="Financial Statement Analyst",
            description="Analyzes financial statements, calculates ratios, and evaluates company health",
        )
        self._fundamental_analyzer = None
        self._ocr_engine = None
        self._layout_parser = None

    @property
    def fundamental_analyzer(self):
        if self._fundamental_analyzer is None:
            from analytics.fundamental_analyzer import FundamentalAnalyzer
            self._fundamental_analyzer = FundamentalAnalyzer()
        return self._fundamental_analyzer

    @property
    def ocr_engine(self):
        if self._ocr_engine is None:
            from vision.ocr_engine import OCREngine
            self._ocr_engine = OCREngine()
        return self._ocr_engine

    @property
    def layout_parser(self):
        if self._layout_parser is None:
            from vision.layout_parser import FinancialLayoutParser
            self._layout_parser = FinancialLayoutParser()
        return self._layout_parser

    def analyze(self, company: str, **kwargs) -> AgentReport:
        """
        Full fundamental analysis for a company.

        Args:
            company: Company ticker (e.g., "HDFC.NS", "AAPL")
            annual_report_path: Optional path to PDF annual report
            financial_images: Optional list of financial document images
            
        Returns:
            AgentReport with fundamental analysis findings
        """
        self.log(f"Starting fundamental analysis for {company}")

        results = {}

        # ─── 1. Market Data Fundamentals ─────────────────────
        try:
            fund_analysis = self.fundamental_analyzer.full_analysis(company)
            results["market_fundamentals"] = fund_analysis
            self.log(f"Fundamental score: {fund_analysis.get('scoring', {}).get('score', 'N/A')}")
        except Exception as e:
            self.log(f"Market fundamental analysis failed: {e}")
            results["market_fundamentals"] = {"error": str(e)}

        # ─── 2. Annual Report Analysis ───────────────────────
        annual_report_path = kwargs.get("annual_report_path")
        if annual_report_path:
            try:
                report_path = Path(annual_report_path)
                if report_path.exists() and report_path.suffix == ".pdf":
                    report_data = self.layout_parser.parse_annual_report(report_path)
                    results["annual_report"] = {
                        "pages_parsed": report_data.get("total_pages", 0),
                        "tables_found": len(report_data.get("tables", [])),
                        "sections": report_data.get("sections", []),
                    }
                    self.log(f"Parsed annual report: {report_data.get('total_pages', 0)} pages")
            except Exception as e:
                self.log(f"Annual report parsing failed: {e}")

        # ─── 3. Financial Document Image Analysis ────────────
        financial_images = kwargs.get("financial_images", [])
        if financial_images:
            extracted_data = []
            for i, img in enumerate(financial_images):
                if isinstance(img, (str, Path)):
                    img = Image.open(img).convert("RGB")

                # Extract numbers via OCR
                numbers = self.ocr_engine.extract_numbers(img)

                # Parse layout for table structure
                layout = self.layout_parser.extract_financial_table(img)

                extracted_data.append({
                    "image_index": i,
                    "numbers_found": len(numbers),
                    "numbers": numbers[:20],  # Top 20 numbers
                    "table_structure": layout,
                })

            results["document_extraction"] = extracted_data
            self.log(f"Extracted data from {len(financial_images)} document images")

        # ─── Determine Overall Signal ────────────────────────
        scoring = results.get("market_fundamentals", {}).get("scoring", {})
        score = scoring.get("score", 50)
        rating = scoring.get("rating", "Hold")

        signal_map = {
            "Strong Buy": "bullish",
            "Buy": "bullish",
            "Hold": "neutral",
            "Sell": "bearish",
            "Strong Sell": "bearish",
        }
        signal = signal_map.get(rating, "neutral")
        confidence = score / 100

        # Build recommendations
        recommendations = []
        ratios = scoring.get("ratios", {})

        if ratios.get("PE_Ratio"):
            pe = ratios["PE_Ratio"]
            if pe < 15:
                recommendations.append(f"Undervalued: P/E of {pe:.1f} below sector average")
            elif pe > 30:
                recommendations.append(f"Overvalued: P/E of {pe:.1f} above sector average")

        if ratios.get("ROE"):
            roe = ratios["ROE"]
            if roe > 0.15:
                recommendations.append(f"Strong profitability: ROE of {roe:.1%}")
            elif roe < 0.08:
                recommendations.append(f"Weak profitability: ROE of {roe:.1%}")

        if ratios.get("Debt_to_Equity"):
            de = ratios["Debt_to_Equity"]
            if de > 1.5:
                recommendations.append(f"High leverage risk: Debt/Equity of {de:.2f}")
            elif de < 0.5:
                recommendations.append(f"Conservative balance sheet: Debt/Equity of {de:.2f}")

        growth = results.get("market_fundamentals", {}).get("growth", {})
        for metric, data in growth.items():
            if isinstance(data, dict):
                trend = data.get("trend", "")
                yoy = data.get("yoy_growth", 0)
                if trend == "growing" and yoy > 10:
                    recommendations.append(f"{metric} growing at {yoy:.1f}% YoY")
                elif trend == "declining":
                    recommendations.append(f"Warning: {metric} declining at {yoy:.1f}% YoY")

        if not recommendations:
            recommendations.append(f"Fundamental rating: {rating} (score: {score:.0f}/100)")

        report = AgentReport(
            agent_name=self.name,
            agent_role=self.role,
            company=company,
            summary=(
                f"Fundamental Analysis: {rating} rating for {company} "
                f"(score: {score:.0f}/100, {confidence:.0%} confidence). "
                f"Key ratios analyzed from market data and document extraction."
            ),
            confidence=confidence,
            signal=signal,
            details=results,
            recommendations=recommendations,
        )

        self.send_message(report.to_dict())
        return report
