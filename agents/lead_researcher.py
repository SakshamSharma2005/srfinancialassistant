"""
Lead Researcher Agent — Synthesizes technical and fundamental analysis into
a final investment recommendation.

This is the "senior analyst" that:
1. Receives reports from Chart Technician and Fundamental Analyst
2. Performs cross-modal correlation analysis
3. Generates a comprehensive, explainable investment thesis
4. Creates visual evidence (heatmaps, annotated charts)
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from .base_agent import BaseAgent, AgentReport, AgentMessage

logger = logging.getLogger(__name__)


class LeadResearcherAgent(BaseAgent):
    """
    The Lead Researcher — Synthesizes all analysis into final recommendations.

    Capabilities:
    - Cross-modal correlation (technical + fundamental)
    - Conflict resolution when signals disagree
    - Risk assessment
    - Investment thesis generation
    - Visual evidence compilation
    """

    def __init__(self):
        super().__init__(
            name="Lead Researcher",
            role="Senior Investment Analyst",
            description="Synthesizes technical and fundamental analysis into investment recommendations",
        )
        self._correlation_engine = None
        self._visual_grounding = None

    @property
    def correlation_engine(self):
        if self._correlation_engine is None:
            from analytics.correlation import CrossModalCorrelation
            self._correlation_engine = CrossModalCorrelation()
        return self._correlation_engine

    @property
    def visual_grounding(self):
        if self._visual_grounding is None:
            from vision.visual_grounding import VisualGrounding
            self._visual_grounding = VisualGrounding()
        return self._visual_grounding

    def analyze(self, company: str, **kwargs) -> AgentReport:
        """
        Synthesize analysis from other agents into a final recommendation.

        Args:
            company: Company ticker
            technical_report: AgentReport from Chart Technician
            fundamental_report: AgentReport from Fundamental Analyst
            
        Returns:
            AgentReport with synthesized investment recommendation
        """
        self.log(f"Synthesizing analysis for {company}")

        tech_report: Optional[AgentReport] = kwargs.get("technical_report")
        fund_report: Optional[AgentReport] = kwargs.get("fundamental_report")

        results = {
            "technical_input": tech_report.to_dict() if tech_report else None,
            "fundamental_input": fund_report.to_dict() if fund_report else None,
        }

        # ─── 1. Cross-Modal Correlation ──────────────────────
        correlation_report = None
        if tech_report and fund_report:
            try:
                from analytics.correlation import VisualSignal, FundamentalSignal

                # Convert technical signals to VisualSignals
                visual_signals = []
                tech_details = tech_report.details.get("technical_indicators", {})
                tech_signals = tech_details.get("signals", {}).get("signals", [])

                for sig in tech_signals:
                    direction = sig.get("signal", "neutral")
                    if direction in ("overbought", "strong_bearish"):
                        direction = "bearish"
                    elif direction in ("oversold", "strong_bullish"):
                        direction = "bullish"
                    elif direction in ("trending", "ranging"):
                        direction = "neutral"

                    visual_signals.append(VisualSignal(
                        signal_type="technical_indicator",
                        name=f"{sig['indicator']}: {sig['detail']}",
                        direction=direction,
                        confidence=0.7,
                    ))

                # Chart pattern signals
                chart_analysis = tech_report.details.get("chart_analysis", [])
                for chart in chart_analysis:
                    patterns = chart.get("patterns", {}).get("patterns", [])
                    for p in patterns:
                        visual_signals.append(VisualSignal(
                            signal_type="candlestick_pattern",
                            name=p.get("pattern", "Unknown"),
                            direction=p.get("signal", "neutral"),
                            confidence=p.get("pattern_confidence", 0.5),
                        ))

                # Convert fundamental signals to FundamentalSignals
                fundamental_signals = []
                fund_signals = fund_report.details.get("market_fundamentals", {}).get("signals", [])
                for sig in fund_signals:
                    fundamental_signals.append(FundamentalSignal(
                        signal_type="financial_ratio",
                        name=sig.get("detail", sig.get("metric", "")),
                        direction=sig.get("direction", "neutral"),
                        magnitude=sig.get("magnitude", 0),
                    ))

                # Run correlation
                if visual_signals and fundamental_signals:
                    correlations = self.correlation_engine.correlate(visual_signals, fundamental_signals)
                    correlation_report = self.correlation_engine.synthesize_report(correlations, company)
                    results["cross_modal_correlation"] = correlation_report
                    self.log(f"Correlation: {correlation_report.get('overall_signal', 'N/A')} "
                             f"({correlation_report.get('confirming_signals', 0)} confirming, "
                             f"{correlation_report.get('contradicting_signals', 0)} contradicting)")

            except Exception as e:
                self.log(f"Correlation analysis failed: {e}")

        # ─── 2. Determine Final Signal ───────────────────────
        signal, confidence = self._determine_final_signal(
            tech_report, fund_report, correlation_report,
        )

        # ─── 3. Risk Assessment ──────────────────────────────
        risk_assessment = self._assess_risk(tech_report, fund_report, correlation_report)
        results["risk_assessment"] = risk_assessment

        # ─── 4. Build Investment Thesis ──────────────────────
        thesis, recommendations = self._build_thesis(
            company, signal, confidence, tech_report, fund_report,
            correlation_report, risk_assessment,
        )

        report = AgentReport(
            agent_name=self.name,
            agent_role=self.role,
            company=company,
            summary=thesis,
            confidence=confidence,
            signal=signal,
            details=results,
            recommendations=recommendations,
        )

        self.send_message(report.to_dict())
        return report

    def _determine_final_signal(
        self,
        tech_report: Optional[AgentReport],
        fund_report: Optional[AgentReport],
        correlation_report: Optional[Dict],
    ) -> tuple:
        """Determine final signal by weighing all inputs."""
        score = 0.0
        weight_sum = 0.0

        # Technical signal (weight: 0.35)
        if tech_report:
            tech_value = {"bullish": 1, "bearish": -1, "neutral": 0}.get(tech_report.signal, 0)
            score += tech_value * tech_report.confidence * 0.35
            weight_sum += 0.35

        # Fundamental signal (weight: 0.40)
        if fund_report:
            fund_value = {"bullish": 1, "bearish": -1, "neutral": 0}.get(fund_report.signal, 0)
            score += fund_value * fund_report.confidence * 0.40
            weight_sum += 0.40

        # Correlation signal (weight: 0.25)
        if correlation_report:
            corr_value = {"bullish": 1, "bearish": -1, "neutral": 0}.get(
                correlation_report.get("overall_signal", "neutral"), 0
            )
            corr_conf = correlation_report.get("confidence", 0.5)
            score += corr_value * corr_conf * 0.25
            weight_sum += 0.25

        if weight_sum > 0:
            normalized = score / weight_sum
        else:
            normalized = 0

        if normalized > 0.3:
            signal = "bullish"
        elif normalized < -0.3:
            signal = "bearish"
        else:
            signal = "neutral"

        confidence = min(abs(normalized), 1.0)

        return signal, round(confidence, 4)

    def _assess_risk(
        self,
        tech_report: Optional[AgentReport],
        fund_report: Optional[AgentReport],
        correlation_report: Optional[Dict],
    ) -> Dict[str, Any]:
        """Assess investment risk based on all signals."""
        risk_factors = []
        risk_score = 0  # 0 = low risk, 100 = high risk

        # Signal disagreement = higher risk
        if tech_report and fund_report:
            if tech_report.signal != fund_report.signal:
                risk_factors.append("Technical and fundamental signals DISAGREE — increased uncertainty")
                risk_score += 25

        # Low confidence = higher risk
        if tech_report and tech_report.confidence < 0.4:
            risk_factors.append("Low confidence in technical analysis")
            risk_score += 15
        if fund_report and fund_report.confidence < 0.4:
            risk_factors.append("Low confidence in fundamental analysis")
            risk_score += 15

        # Contradicting correlations
        if correlation_report:
            contradictions = correlation_report.get("contradicting_signals", 0)
            if contradictions > 2:
                risk_factors.append(f"{contradictions} contradicting cross-modal signals")
                risk_score += contradictions * 8

        # High leverage from fundamentals
        if fund_report:
            ratios = fund_report.details.get("market_fundamentals", {}).get("scoring", {}).get("ratios", {})
            de = ratios.get("Debt_to_Equity", 0)
            if de and de > 1.5:
                risk_factors.append(f"High leverage: Debt/Equity = {de:.2f}")
                risk_score += 20

        risk_score = min(risk_score, 100)

        if risk_score < 25:
            risk_level = "Low"
        elif risk_score < 50:
            risk_level = "Moderate"
        elif risk_score < 75:
            risk_level = "High"
        else:
            risk_level = "Very High"

        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_factors": risk_factors,
        }

    def _build_thesis(
        self, company: str, signal: str, confidence: float,
        tech_report: Optional[AgentReport],
        fund_report: Optional[AgentReport],
        correlation_report: Optional[Dict],
        risk_assessment: Dict,
    ) -> tuple:
        """Build the final investment thesis and recommendations."""

        # ─── Thesis ──────────────────────────────────────────
        signal_word = {
            "bullish": "POSITIVE/BUY",
            "bearish": "NEGATIVE/SELL",
            "neutral": "NEUTRAL/HOLD",
        }[signal]

        thesis_parts = [
            f"Investment Thesis for {company}: {signal_word} "
            f"(Confidence: {confidence:.0%}, Risk: {risk_assessment['risk_level']})",
        ]

        if tech_report:
            thesis_parts.append(
                f"Technical View ({tech_report.signal.upper()}, {tech_report.confidence:.0%}): "
                f"{tech_report.summary}"
            )
        if fund_report:
            thesis_parts.append(
                f"Fundamental View ({fund_report.signal.upper()}, {fund_report.confidence:.0%}): "
                f"{fund_report.summary}"
            )
        if correlation_report:
            thesis_parts.append(
                f"Cross-Modal: {correlation_report.get('summary', 'N/A')}"
            )

        thesis = " | ".join(thesis_parts)

        # ─── Recommendations ─────────────────────────────────
        recommendations = []

        # Primary recommendation
        if signal == "bullish" and confidence > 0.6:
            recommendations.append(f"STRONG BUY: Initiate or increase position in {company}")
        elif signal == "bullish":
            recommendations.append(f"BUY: Consider building position in {company} gradually")
        elif signal == "bearish" and confidence > 0.6:
            recommendations.append(f"STRONG SELL: Exit or reduce position in {company}")
        elif signal == "bearish":
            recommendations.append(f"SELL: Consider reducing exposure to {company}")
        else:
            recommendations.append(f"HOLD: Maintain current position in {company}, monitor for clearer signals")

        # Risk-based recommendations
        if risk_assessment["risk_level"] in ("High", "Very High"):
            recommendations.append("⚠ HIGH RISK: Use smaller position sizes and tight stop-losses")

        # Agent-specific recommendations
        if tech_report:
            recommendations.extend(tech_report.recommendations[:3])
        if fund_report:
            recommendations.extend(fund_report.recommendations[:3])

        return thesis, recommendations
