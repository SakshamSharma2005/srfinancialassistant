"""
Chart Technician Agent — Analyzes price charts, identifies patterns, provides technical signals.

This agent acts as the "visual analyst" — it reads charts, detects candlestick patterns,
computes technical indicators, and generates trading signals based solely on price action.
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


class ChartTechnicianAgent(BaseAgent):
    """
    The Chart Technician — Expert in technical analysis.
    
    Capabilities:
    - Chart type classification
    - Candlestick pattern detection (Hammer, Engulfing, Doji, etc.)
    - Technical indicator computation (RSI, MACD, Bollinger, etc.)
    - Support/resistance level identification
    - Trend analysis via Time-Series ViT
    """

    def __init__(self):
        super().__init__(
            name="Chart Technician",
            role="Technical Analyst",
            description="Analyzes price charts, identifies candlestick patterns, and provides technical trading signals",
        )
        self._chart_interpreter = None
        self._candlestick_detector = None
        self._technical_analyzer = None
        self._ts_vit = None

    @property
    def chart_interpreter(self):
        if self._chart_interpreter is None:
            from vision.chart_interpreter import ChartInterpreter
            self._chart_interpreter = ChartInterpreter()
        return self._chart_interpreter

    @property
    def candlestick_detector(self):
        if self._candlestick_detector is None:
            from vision.candlestick_detector import CandlestickPatternDetector
            self._candlestick_detector = CandlestickPatternDetector()
        return self._candlestick_detector

    @property
    def technical_analyzer(self):
        if self._technical_analyzer is None:
            from analytics.technical_analyzer import TechnicalAnalyzer
            self._technical_analyzer = TechnicalAnalyzer()
        return self._technical_analyzer

    def analyze(self, company: str, **kwargs) -> AgentReport:
        """
        Full technical analysis for a company.

        Args:
            company: Company ticker (e.g., "HDFC.NS", "AAPL")
            chart_images: Optional list of chart images to analyze
            
        Returns:
            AgentReport with technical analysis findings
        """
        self.log(f"Starting technical analysis for {company}")

        results = {}
        signals_summary = []
        overall_bullish = 0
        overall_bearish = 0

        # ─── 1. Technical Indicator Analysis ─────────────────
        try:
            tech_analysis = self.technical_analyzer.full_analysis(company)
            results["technical_indicators"] = tech_analysis

            if "signals" in tech_analysis:
                sig = tech_analysis["signals"]
                overall_bullish += sig.get("bullish_count", 0)
                overall_bearish += sig.get("bearish_count", 0)
                signals_summary.extend(sig.get("signals", []))

            self.log(f"Technical indicators computed: {tech_analysis.get('signals', {}).get('overall', 'N/A')}")
        except Exception as e:
            self.log(f"Technical indicator analysis failed: {e}")
            results["technical_indicators"] = {"error": str(e)}

        # ─── 2. Chart Image Analysis ─────────────────────────
        chart_images = kwargs.get("chart_images", [])
        if chart_images:
            chart_results = []
            for i, img in enumerate(chart_images):
                if isinstance(img, (str, Path)):
                    img = Image.open(img).convert("RGB")

                # Classify chart type
                classification = self.chart_interpreter.classify_chart(img)

                # Detect candlestick patterns
                pattern_analysis = self.candlestick_detector.analyze_chart(img)

                chart_results.append({
                    "chart_index": i,
                    "classification": classification,
                    "patterns": pattern_analysis,
                })

                # Aggregate pattern signals
                if pattern_analysis.get("overall_signal") == "bullish":
                    overall_bullish += 2
                elif pattern_analysis.get("overall_signal") == "bearish":
                    overall_bearish += 2

            results["chart_analysis"] = chart_results
            self.log(f"Analyzed {len(chart_images)} chart images")

        # ─── 3. Time-Series Analysis ─────────────────────────
        chart_sequence = kwargs.get("chart_sequence")
        if chart_sequence is not None:
            try:
                from analytics.time_series_vit import TimeSeriesVisionTransformer
                if self._ts_vit is None:
                    self._ts_vit = TimeSeriesVisionTransformer()
                    self._ts_vit.to(config.DEVICE)

                ts_result = self._ts_vit.predict(chart_sequence.to(config.DEVICE))
                results["temporal_analysis"] = ts_result
                self.log(f"Temporal analysis: {ts_result['prediction']} ({ts_result['confidence']:.1%})")
            except Exception as e:
                self.log(f"Temporal analysis failed: {e}")

        # ─── Determine Overall Signal ────────────────────────
        if overall_bullish > overall_bearish + 2:
            signal = "bullish"
        elif overall_bearish > overall_bullish + 2:
            signal = "bearish"
        else:
            signal = "neutral"

        confidence = min(abs(overall_bullish - overall_bearish) / max(overall_bullish + overall_bearish, 1), 1.0)

        # Build recommendations
        recommendations = []
        if signal == "bullish":
            recommendations.append(f"Technical signals favor LONG positions for {company}")
            if overall_bullish > 5:
                recommendations.append("Strong multi-indicator confirmation — high confidence")
        elif signal == "bearish":
            recommendations.append(f"Technical signals favor SHORT/EXIT positions for {company}")
            if overall_bearish > 5:
                recommendations.append("Strong multi-indicator confirmation — high confidence")
        else:
            recommendations.append(f"Mixed technical signals for {company} — WAIT for clarity")

        # Add specific indicator-based recommendations
        for sig in signals_summary:
            if sig["signal"] in ("strong_bullish", "strong_bearish"):
                recommendations.append(f"{sig['indicator']}: {sig['detail']}")

        report = AgentReport(
            agent_name=self.name,
            agent_role=self.role,
            company=company,
            summary=(
                f"Technical Analysis: {signal.upper()} outlook for {company} "
                f"({confidence:.0%} confidence). "
                f"{overall_bullish} bullish vs {overall_bearish} bearish signals."
            ),
            confidence=confidence,
            signal=signal,
            details=results,
            recommendations=recommendations,
        )

        self.send_message(report.to_dict())
        return report
