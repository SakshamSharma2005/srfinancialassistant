"""
Agent Orchestrator — Manages the multi-agent analysis pipeline.

Coordinates the Chart Technician, Fundamental Analyst, and Lead Researcher
agents to produce a comprehensive investment analysis.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from .base_agent import AgentReport
from .chart_technician import ChartTechnicianAgent
from .fundamental_analyst import FundamentalAnalystAgent
from .lead_researcher import LeadResearcherAgent

logger = logging.getLogger(__name__)


class AgentOrchestrator:
    """
    Orchestrates the multi-agent analysis pipeline.

    Pipeline:
    1. Chart Technician analyzes price charts and technical indicators
    2. Fundamental Analyst evaluates financial statements and ratios
    3. Lead Researcher synthesizes both into a final recommendation

    Each agent runs independently, then the Lead Researcher performs
    cross-modal correlation to produce the final investment thesis.
    """

    def __init__(self):
        self.chart_technician = ChartTechnicianAgent()
        self.fundamental_analyst = FundamentalAnalystAgent()
        self.lead_researcher = LeadResearcherAgent()
        self.run_history: List[Dict] = []

    def analyze(
        self,
        company: str,
        chart_images: Optional[List] = None,
        chart_sequence=None,
        annual_report_path: Optional[str] = None,
        financial_images: Optional[List] = None,
        mode: str = "full",
    ) -> Dict[str, Any]:
        """
        Run the full multi-agent analysis pipeline.

        Args:
            company: Company ticker (e.g., "HDFC.NS", "AAPL")
            chart_images: List of chart images (PIL, path, or numpy)
            chart_sequence: Temporal sequence tensor for TS-ViT [1, T, C, H, W]
            annual_report_path: Path to annual report PDF
            financial_images: List of financial document images
            mode: "full", "technical", "fundamental", "quick"

        Returns:
            Comprehensive analysis report dictionary
        """
        start_time = datetime.now()
        logger.info(f"{'='*60}")
        logger.info(f"VISION-AGENT ANALYSIS: {company}")
        logger.info(f"Mode: {mode}")
        logger.info(f"{'='*60}")

        reports = {}

        # ─── Stage 1: Technical Analysis ─────────────────────
        tech_report = None
        if mode in ("full", "technical", "quick"):
            logger.info("\n[STAGE 1] Chart Technician analyzing...")
            try:
                tech_report = self.chart_technician.analyze(
                    company,
                    chart_images=chart_images or [],
                    chart_sequence=chart_sequence,
                )
                reports["technical"] = tech_report
                logger.info(f"  → {tech_report.signal.upper()} ({tech_report.confidence:.0%})")
            except Exception as e:
                logger.error(f"  → Technical analysis failed: {e}")

        # ─── Stage 2: Fundamental Analysis ───────────────────
        fund_report = None
        if mode in ("full", "fundamental", "quick"):
            logger.info("\n[STAGE 2] Fundamental Analyst analyzing...")
            try:
                fund_report = self.fundamental_analyst.analyze(
                    company,
                    annual_report_path=annual_report_path,
                    financial_images=financial_images or [],
                )
                reports["fundamental"] = fund_report
                logger.info(f"  → {fund_report.signal.upper()} ({fund_report.confidence:.0%})")
            except Exception as e:
                logger.error(f"  → Fundamental analysis failed: {e}")

        # ─── Stage 3: Lead Researcher Synthesis ──────────────
        lead_report = None
        if mode in ("full", "quick"):
            logger.info("\n[STAGE 3] Lead Researcher synthesizing...")
            try:
                lead_report = self.lead_researcher.analyze(
                    company,
                    technical_report=tech_report,
                    fundamental_report=fund_report,
                )
                reports["synthesis"] = lead_report
                logger.info(f"  → FINAL: {lead_report.signal.upper()} ({lead_report.confidence:.0%})")
            except Exception as e:
                logger.error(f"  → Synthesis failed: {e}")

        # ─── Compile Final Report ────────────────────────────
        duration = (datetime.now() - start_time).total_seconds()
        final_report = self._compile_report(company, reports, mode, duration)

        # Save to history
        self.run_history.append(final_report)

        # Print summary
        self._print_summary(final_report)

        return final_report

    def _compile_report(
        self,
        company: str,
        reports: Dict[str, AgentReport],
        mode: str,
        duration: float,
    ) -> Dict[str, Any]:
        """Compile all agent reports into a final output."""
        synthesis = reports.get("synthesis")

        return {
            "company": company,
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "duration_seconds": round(duration, 2),
            "final_signal": synthesis.signal if synthesis else "unknown",
            "final_confidence": synthesis.confidence if synthesis else 0,
            "investment_thesis": synthesis.summary if synthesis else "Analysis incomplete",
            "recommendations": synthesis.recommendations if synthesis else [],
            "risk_assessment": synthesis.details.get("risk_assessment", {}) if synthesis else {},
            "agents": {
                name: report.to_dict()
                for name, report in reports.items()
            },
        }

    def _print_summary(self, report: Dict[str, Any]):
        """Print a human-readable summary of the analysis."""
        logger.info(f"\n{'='*60}")
        logger.info(f"ANALYSIS COMPLETE: {report['company']}")
        logger.info(f"{'='*60}")
        logger.info(f"Signal:     {report['final_signal'].upper()}")
        logger.info(f"Confidence: {report['final_confidence']:.0%}")
        logger.info(f"Duration:   {report['duration_seconds']:.1f}s")
        logger.info(f"\nThesis: {report['investment_thesis']}")

        risk = report.get("risk_assessment", {})
        if risk:
            logger.info(f"Risk Level: {risk.get('risk_level', 'N/A')} ({risk.get('risk_score', 0)}/100)")

        logger.info(f"\nRecommendations:")
        for i, rec in enumerate(report.get("recommendations", []), 1):
            logger.info(f"  {i}. {rec}")
        logger.info(f"{'='*60}\n")

    def save_report(self, report: Dict[str, Any], path: Optional[Path] = None):
        """Save analysis report to JSON file."""
        if path is None:
            path = config.OUTPUT_DIR / f"analysis_{report['company']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Report saved to {path}")
        return path

    def batch_analyze(
        self,
        companies: List[str],
        mode: str = "quick",
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Analyze multiple companies."""
        results = []
        for company in companies:
            try:
                result = self.analyze(company, mode=mode, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze {company}: {e}")
                results.append({"company": company, "error": str(e)})
        return results
