"""
Cross-Modal Correlation — Connects visual chart signals with textual/fundamental data.

This is the key innovation: instead of analyzing charts and reports independently,
the correlation layer finds meaningful connections:
  "Bullish Engulfing pattern on HDFC candle chart (Vision) occurring right after 
   the EBITDA growth announcement in the quarterly report (Textual/Table Data)."
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


@dataclass
class VisualSignal:
    """A signal derived from visual/chart analysis."""
    signal_type: str           # "candlestick_pattern", "chart_trend", "support_resistance"
    name: str                  # "Bullish Engulfing", "Uptrend", "Support at 1500"
    direction: str             # "bullish", "bearish", "neutral"
    confidence: float          # 0.0 to 1.0
    timestamp: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class FundamentalSignal:
    """A signal derived from fundamental/textual analysis."""
    signal_type: str           # "earnings", "revenue", "ratio_change", "announcement"
    name: str                  # "EBITDA grew 15%", "P/E below sector average"
    direction: str             # "positive", "negative", "neutral"
    magnitude: float           # Percentage change or absolute value
    timestamp: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class CorrelationResult:
    """Result of cross-modal correlation analysis."""
    visual_signal: VisualSignal
    fundamental_signal: FundamentalSignal
    correlation_score: float   # -1.0 to 1.0 (negative = contradictory)
    alignment: str             # "confirming", "contradicting", "independent"
    explanation: str           # Human-readable explanation
    trading_implication: str   # What this means for trading/investing


class CrossModalFusionNetwork(nn.Module):
    """
    Neural network that fuses visual and textual embeddings to compute
    cross-modal correlation scores.
    """

    def __init__(self, visual_dim: int = 768, text_dim: int = 768, hidden_dim: int = 512):
        super().__init__()

        # Project both modalities to shared space
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Cross-attention for inter-modal reasoning
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True,
        )

        # Fusion and prediction head
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 3),  # [confirming, contradicting, independent]
        )

        # Correlation score regressor
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Tanh(),  # Output in [-1, 1]
        )

    def forward(
        self,
        visual_embeds: torch.Tensor,   # [B, visual_dim]
        text_embeds: torch.Tensor,     # [B, text_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            alignment_logits: [B, 3] (confirming, contradicting, independent)
            correlation_score: [B, 1] in [-1, 1]
        """
        v = self.visual_proj(visual_embeds).unsqueeze(1)  # [B, 1, hidden]
        t = self.text_proj(text_embeds).unsqueeze(1)       # [B, 1, hidden]

        # Cross-attention: visual attends to text
        cross_out, _ = self.cross_attention(v, t, t)  # [B, 1, hidden]
        cross_out = cross_out.squeeze(1)               # [B, hidden]
        v = v.squeeze(1)

        # Fuse
        fused = torch.cat([cross_out, v], dim=-1)  # [B, hidden*2]

        alignment_logits = self.fusion(fused)
        correlation_score = self.score_head(fused)

        return alignment_logits, correlation_score


class CrossModalCorrelation:
    """
    Main correlation engine that connects visual signals with fundamental signals.
    
    Workflow:
    1. Receives visual signals from ChartInterpreter/CandlestickDetector
    2. Receives fundamental signals from FundamentalAnalyzer/LayoutParser
    3. Computes correlation scores and alignment
    4. Generates human-readable explanations
    """

    # Signal compatibility matrix (heuristic baseline)
    COMPATIBILITY = {
        ("bullish", "positive"): ("confirming", 0.8),
        ("bearish", "negative"): ("confirming", 0.8),
        ("bullish", "negative"): ("contradicting", -0.7),
        ("bearish", "positive"): ("contradicting", -0.7),
        ("neutral", "positive"): ("independent", 0.1),
        ("neutral", "negative"): ("independent", -0.1),
        ("bullish", "neutral"): ("independent", 0.2),
        ("bearish", "neutral"): ("independent", -0.2),
        ("neutral", "neutral"): ("independent", 0.0),
    }

    def __init__(self, device: torch.device = None, use_neural: bool = True):
        self.device = device or config.DEVICE
        self.use_neural = use_neural
        self.fusion_model = None

        if use_neural:
            self.fusion_model = CrossModalFusionNetwork()
            self.fusion_model.to(self.device)
            self.fusion_model.eval()

    def correlate(
        self,
        visual_signals: List[VisualSignal],
        fundamental_signals: List[FundamentalSignal],
    ) -> List[CorrelationResult]:
        """
        Compute cross-modal correlations between all visual and fundamental signal pairs.
        """
        results = []

        for v_signal in visual_signals:
            for f_signal in fundamental_signals:
                result = self._correlate_pair(v_signal, f_signal)
                results.append(result)

        # Sort by absolute correlation score (strongest first)
        results.sort(key=lambda r: abs(r.correlation_score), reverse=True)
        return results

    def _correlate_pair(
        self,
        visual: VisualSignal,
        fundamental: FundamentalSignal,
    ) -> CorrelationResult:
        """Compute correlation between a single visual-fundamental signal pair."""

        # Heuristic baseline
        key = (visual.direction, fundamental.direction)
        alignment, base_score = self.COMPATIBILITY.get(key, ("independent", 0.0))

        # Adjust by confidence and magnitude
        confidence_weight = visual.confidence * min(abs(fundamental.magnitude) / 100, 1.0)
        correlation_score = base_score * (0.5 + 0.5 * confidence_weight)

        # Neural refinement when available
        if self.use_neural and self.fusion_model is not None:
            try:
                direction_map = {"bullish": [1, 0, 0], "bearish": [0, 1, 0], "neutral": [0, 0, 1],
                                 "positive": [1, 0, 0], "negative": [0, 1, 0]}
                v_dir = direction_map.get(visual.direction, [0, 0, 1])
                f_dir = direction_map.get(fundamental.direction, [0, 0, 1])
                v_embed = torch.zeros(1, 768, device=self.device)
                v_embed[0, :3] = torch.tensor(v_dir, dtype=torch.float32)
                v_embed[0, 3] = visual.confidence
                t_embed = torch.zeros(1, 768, device=self.device)
                t_embed[0, :3] = torch.tensor(f_dir, dtype=torch.float32)
                t_embed[0, 3] = min(abs(fundamental.magnitude) / 100, 1.0)

                with torch.no_grad():
                    align_logits, neural_score = self.fusion_model(v_embed, t_embed)
                    align_pred = torch.softmax(align_logits, dim=-1)
                    align_labels = ["confirming", "contradicting", "independent"]
                    neural_alignment = align_labels[align_pred.argmax(dim=-1).item()]
                    neural_corr = neural_score.item()

                # Blend heuristic (70%) and neural (30%) — neural is untrained, so heuristic dominates
                correlation_score = 0.7 * correlation_score + 0.3 * neural_corr
                if align_pred.max().item() > 0.6:
                    alignment = neural_alignment
            except Exception as e:
                logger.debug(f"Neural correlation fallback: {e}")

        # Temporal proximity bonus: closer events have stronger correlation
        if visual.timestamp and fundamental.timestamp:
            try:
                v_time = datetime.fromisoformat(visual.timestamp)
                f_time = datetime.fromisoformat(fundamental.timestamp)
                days_apart = abs((v_time - f_time).days)
                temporal_factor = max(0.0, 1.0 - days_apart / 30)  # Decay over 30 days
                correlation_score *= (0.5 + 0.5 * temporal_factor)
            except (ValueError, TypeError):
                pass

        # Generate explanation
        explanation = self._generate_explanation(visual, fundamental, alignment, correlation_score)
        implication = self._generate_implication(visual, fundamental, alignment)

        return CorrelationResult(
            visual_signal=visual,
            fundamental_signal=fundamental,
            correlation_score=round(correlation_score, 4),
            alignment=alignment,
            explanation=explanation,
            trading_implication=implication,
        )

    def _generate_explanation(
        self, visual: VisualSignal, fundamental: FundamentalSignal,
        alignment: str, score: float,
    ) -> str:
        """Generate human-readable explanation of the correlation."""
        templates = {
            "confirming": (
                f"The {visual.name} pattern ({visual.direction}) on the chart "
                f"CONFIRMS the {fundamental.name} ({fundamental.direction}) from fundamental data. "
                f"Both signals point in the same direction with correlation score {score:.2f}."
            ),
            "contradicting": (
                f"The {visual.name} pattern ({visual.direction}) on the chart "
                f"CONTRADICTS the {fundamental.name} ({fundamental.direction}) from fundamental data. "
                f"Signals are misaligned (score: {score:.2f}). Exercise caution."
            ),
            "independent": (
                f"The {visual.name} pattern ({visual.direction}) appears "
                f"INDEPENDENT of the {fundamental.name} ({fundamental.direction}). "
                f"Low correlation ({score:.2f}) suggests these are unrelated signals."
            ),
        }
        return templates.get(alignment, f"Correlation: {score:.2f}")

    def _generate_implication(
        self, visual: VisualSignal, fundamental: FundamentalSignal, alignment: str,
    ) -> str:
        """Generate trading/investment implication."""
        if alignment == "confirming":
            if visual.direction == "bullish":
                return (
                    f"Strong BUY signal: {visual.name} pattern confirmed by {fundamental.name}. "
                    f"Consider initiating or adding to long positions with confidence."
                )
            elif visual.direction == "bearish":
                return (
                    f"Strong SELL signal: {visual.name} pattern confirmed by {fundamental.name}. "
                    f"Consider reducing exposure or initiating short positions."
                )
        elif alignment == "contradicting":
            return (
                f"CAUTION: Technical ({visual.direction}) and fundamental ({fundamental.direction}) "
                f"signals conflict. Wait for clarity or reduce position size."
            )
        return (
            f"NEUTRAL: No strong cross-modal signal. "
            f"Monitor {visual.name} and {fundamental.name} independently."
        )

    def synthesize_report(
        self, correlations: List[CorrelationResult], company: str = "Unknown",
    ) -> Dict[str, Any]:
        """
        Synthesize all correlations into a comprehensive analysis report.
        """
        if not correlations:
            return {
                "company": company,
                "overall_signal": "insufficient_data",
                "confidence": 0.0,
                "summary": "Insufficient data for cross-modal analysis.",
                "correlations": [],
            }

        # Aggregate scores
        confirming = [c for c in correlations if c.alignment == "confirming"]
        contradicting = [c for c in correlations if c.alignment == "contradicting"]
        independent = [c for c in correlations if c.alignment == "independent"]

        avg_score = np.mean([c.correlation_score for c in correlations])
        max_confirming = max([c.correlation_score for c in confirming], default=0)
        max_contradicting = min([c.correlation_score for c in contradicting], default=0)

        # Overall signal
        if avg_score > 0.3:
            overall = "bullish"
        elif avg_score < -0.3:
            overall = "bearish"
        else:
            overall = "neutral"

        confidence = min(abs(avg_score) * 1.5, 1.0)

        return {
            "company": company,
            "overall_signal": overall,
            "confidence": round(confidence, 4),
            "average_correlation": round(avg_score, 4),
            "confirming_signals": len(confirming),
            "contradicting_signals": len(contradicting),
            "independent_signals": len(independent),
            "strongest_confirmation": confirming[0].explanation if confirming else "None",
            "strongest_contradiction": contradicting[0].explanation if contradicting else "None",
            "summary": (
                f"Cross-modal analysis of {company}: {overall.upper()} outlook "
                f"({confidence:.0%} confidence) based on {len(correlations)} signal pairs. "
                f"{len(confirming)} confirming, {len(contradicting)} contradicting, "
                f"{len(independent)} independent signals."
            ),
            "correlations": [
                {
                    "visual": c.visual_signal.name,
                    "fundamental": c.fundamental_signal.name,
                    "alignment": c.alignment,
                    "score": c.correlation_score,
                    "implication": c.trading_implication,
                }
                for c in correlations
            ],
        }
