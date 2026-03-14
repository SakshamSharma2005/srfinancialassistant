"""
Fundamental Analyzer — Evaluates company financial health from statements and ratios.

Processes data from SEC EDGAR, NSE filings, and OCR-extracted tables
to compute fundamental metrics: EBITDA, P/E, ROE, Debt/Equity, etc.
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class FundamentalAnalyzer:
    """
    Analyzes company fundamentals from financial data:
    - Computes key financial ratios
    - Evaluates financial health
    - Scores against sector benchmarks
    - Generates fundamental signals for correlation
    """

    # Sector benchmark defaults (can be customized per sector)
    BENCHMARKS = {
        "PE_Ratio": {"low": 10, "high": 25, "ideal": 15},
        "PB_Ratio": {"low": 1.0, "high": 5.0, "ideal": 2.0},
        "ROE": {"low": 0.08, "high": 0.25, "ideal": 0.15},
        "ROA": {"low": 0.03, "high": 0.12, "ideal": 0.07},
        "Debt_to_Equity": {"low": 0.0, "high": 1.5, "ideal": 0.5},
        "Current_Ratio": {"low": 1.0, "high": 3.0, "ideal": 1.5},
        "Operating_Margin": {"low": 0.05, "high": 0.30, "ideal": 0.15},
        "Net_Margin": {"low": 0.03, "high": 0.20, "ideal": 0.10},
        "Dividend_Yield": {"low": 0.01, "high": 0.06, "ideal": 0.03},
    }

    def __init__(self):
        self.financial_data = {}

    def load_from_dataframe(self, df: pd.DataFrame, company: str = "Unknown"):
        """Load financial data from a DataFrame."""
        self.financial_data[company] = df
        logger.info(f"Loaded {len(df)} records for {company}")

    def load_from_yfinance(self, ticker: str) -> Dict[str, Any]:
        """Load fundamental data from Yahoo Finance."""
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)

            info = stock.info
            income_stmt = stock.income_stmt
            balance_sheet = stock.balance_sheet
            cashflow = stock.cashflow

            data = {
                "info": info,
                "income_statement": income_stmt,
                "balance_sheet": balance_sheet,
                "cash_flow": cashflow,
            }

            self.financial_data[ticker] = data
            logger.info(f"Loaded yfinance data for {ticker}")
            return data

        except Exception as e:
            logger.error(f"Failed to load yfinance data for {ticker}: {e}")
            return {}

    def compute_ratios(self, ticker: str) -> Dict[str, float]:
        """Compute key financial ratios for a company."""
        data = self.financial_data.get(ticker)
        if not data:
            return {}

        ratios = {}

        if isinstance(data, dict) and "info" in data:
            info = data["info"]
            ratios = {
                "PE_Ratio": info.get("trailingPE", info.get("forwardPE", None)),
                "PB_Ratio": info.get("priceToBook", None),
                "ROE": info.get("returnOnEquity", None),
                "ROA": info.get("returnOnAssets", None),
                "Debt_to_Equity": info.get("debtToEquity", None),
                "Current_Ratio": info.get("currentRatio", None),
                "Operating_Margin": info.get("operatingMargins", None),
                "Net_Margin": info.get("profitMargins", None),
                "Revenue": info.get("totalRevenue", None),
                "EBITDA": info.get("ebitda", None),
                "Market_Cap": info.get("marketCap", None),
                "Dividend_Yield": info.get("dividendYield", None),
                "Free_Cash_Flow": info.get("freeCashflow", None),
                "EPS": info.get("trailingEps", None),
                "Revenue_Growth": info.get("revenueGrowth", None),
                "Earnings_Growth": info.get("earningsGrowth", None),
            }

            # Scale debt/equity (yfinance gives percentage)
            if ratios.get("Debt_to_Equity") is not None:
                ratios["Debt_to_Equity"] = ratios["Debt_to_Equity"] / 100

        elif isinstance(data, pd.DataFrame):
            # From direct DataFrame
            latest = data.iloc[-1] if len(data) > 0 else {}
            ratios = {col: latest.get(col) for col in config.FUNDAMENTAL_METRICS if col in data.columns}

        # Clean None values
        ratios = {k: v for k, v in ratios.items() if v is not None}
        return ratios

    def score_company(self, ticker: str) -> Dict[str, Any]:
        """
        Score a company's fundamentals against benchmarks.
        Returns a score from 0-100 and breakdown by metric.
        """
        ratios = self.compute_ratios(ticker)
        if not ratios:
            return {"score": 0, "breakdown": {}, "error": "No ratio data available"}

        scores = {}
        for metric, value in ratios.items():
            if metric in self.BENCHMARKS:
                bench = self.BENCHMARKS[metric]
                # Score: 100 when at ideal, decreasing toward extremes
                if metric in ("Debt_to_Equity",):
                    # Lower is better
                    if value <= bench["ideal"]:
                        scores[metric] = 100
                    elif value <= bench["high"]:
                        scores[metric] = max(0, 100 - (value - bench["ideal"]) / (bench["high"] - bench["ideal"]) * 60)
                    else:
                        scores[metric] = max(0, 40 - (value - bench["high"]) / bench["high"] * 40)
                elif metric in ("PE_Ratio",):
                    # Moderate is best
                    deviation = abs(value - bench["ideal"]) / bench["ideal"]
                    scores[metric] = max(0, 100 - deviation * 50)
                else:
                    # Higher is generally better (ROE, margins, etc.)
                    if value >= bench["ideal"]:
                        scores[metric] = min(100, 80 + (value - bench["ideal"]) / bench["ideal"] * 20)
                    elif value >= bench["low"]:
                        scores[metric] = value / bench["ideal"] * 80
                    else:
                        scores[metric] = max(0, value / bench["low"] * 40)

        overall_score = np.mean(list(scores.values())) if scores else 0

        return {
            "score": round(overall_score, 1),
            "breakdown": {k: round(v, 1) for k, v in scores.items()},
            "ratios": ratios,
            "rating": self._score_to_rating(overall_score),
        }

    @staticmethod
    def _score_to_rating(score: float) -> str:
        if score >= 80:
            return "Strong Buy"
        elif score >= 65:
            return "Buy"
        elif score >= 50:
            return "Hold"
        elif score >= 35:
            return "Sell"
        else:
            return "Strong Sell"

    def generate_signals(self, ticker: str) -> List[Dict[str, Any]]:
        """Generate fundamental signals for cross-modal correlation."""
        ratios = self.compute_ratios(ticker)
        signals = []

        for metric, value in ratios.items():
            if metric not in self.BENCHMARKS:
                continue

            bench = self.BENCHMARKS[metric]

            if metric == "Debt_to_Equity":
                if value < bench["ideal"]:
                    signals.append({
                        "metric": metric, "value": value,
                        "direction": "positive",
                        "magnitude": ((bench["ideal"] - value) / bench["ideal"]) * 100,
                        "detail": f"{metric} = {value:.2f} (below ideal {bench['ideal']})",
                    })
                elif value > bench["high"]:
                    signals.append({
                        "metric": metric, "value": value,
                        "direction": "negative",
                        "magnitude": -((value - bench["high"]) / bench["high"]) * 100,
                        "detail": f"{metric} = {value:.2f} (above threshold {bench['high']})",
                    })
            else:
                if value > bench["ideal"]:
                    signals.append({
                        "metric": metric, "value": value,
                        "direction": "positive",
                        "magnitude": ((value - bench["ideal"]) / bench["ideal"]) * 100,
                        "detail": f"{metric} = {value:.4f} (above ideal {bench['ideal']})",
                    })
                elif value < bench["low"]:
                    signals.append({
                        "metric": metric, "value": value,
                        "direction": "negative",
                        "magnitude": -((bench["low"] - value) / bench["low"]) * 100,
                        "detail": f"{metric} = {value:.4f} (below minimum {bench['low']})",
                    })
                else:
                    signals.append({
                        "metric": metric, "value": value,
                        "direction": "neutral",
                        "magnitude": 0,
                        "detail": f"{metric} = {value:.4f} (within range)",
                    })

        return signals

    def growth_analysis(self, ticker: str) -> Dict[str, Any]:
        """Analyze growth trends from historical data."""
        data = self.financial_data.get(ticker)
        if not data:
            return {"error": "No data"}

        growth = {}

        if isinstance(data, dict) and "income_statement" in data:
            income = data["income_statement"]
            if income is not None and not income.empty:
                for metric in ["Total Revenue", "EBITDA", "Net Income"]:
                    if metric in income.index:
                        values = income.loc[metric].dropna().sort_index()
                        if len(values) >= 2:
                            yoy_growth = (values.iloc[-1] / values.iloc[-2] - 1) * 100
                            cagr = ((values.iloc[-1] / values.iloc[0]) ** (1 / max(len(values) - 1, 1)) - 1) * 100
                            growth[metric] = {
                                "yoy_growth": round(yoy_growth, 2),
                                "cagr": round(cagr, 2),
                                "trend": "growing" if yoy_growth > 0 else "declining",
                            }

        return growth

    def full_analysis(self, ticker: str) -> Dict[str, Any]:
        """Complete fundamental analysis for a ticker."""
        # Load data if not already loaded
        if ticker not in self.financial_data:
            self.load_from_yfinance(ticker)

        ratios = self.compute_ratios(ticker)
        scoring = self.score_company(ticker)
        signals = self.generate_signals(ticker)
        growth = self.growth_analysis(ticker)

        return {
            "ticker": ticker,
            "ratios": ratios,
            "scoring": scoring,
            "signals": signals,
            "growth": growth,
            "fundamental_rating": scoring.get("rating", "N/A"),
        }
