"""
Technical Analyzer — Computes technical indicators from OHLCV price data.

Provides RSI, MACD, Bollinger Bands, Moving Averages, and more,
along with signal generation for technical trading decisions.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class TechnicalAnalyzer:
    """
    Computes technical indicators and generates trading signals from OHLCV data.
    Works with both live market data (via yfinance) and extracted chart data.
    """

    def __init__(self):
        self.indicators_computed = False

    def fetch_market_data(
        self, ticker: str, period: str = "2y", interval: str = "1d",
    ) -> pd.DataFrame:
        """Fetch OHLCV data from Yahoo Finance."""
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)
            logger.info(f"Fetched {len(df)} rows for {ticker}")
            return df
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {e}")
            return pd.DataFrame()

    def compute_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all technical indicators on OHLCV DataFrame."""
        if df.empty:
            return df

        df = df.copy()

        # ─── Moving Averages ─────────────────────────────────
        df["SMA_20"] = df["Close"].rolling(window=20).mean()
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["SMA_200"] = df["Close"].rolling(window=200).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

        # ─── MACD ────────────────────────────────────────────
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

        # ─── RSI ─────────────────────────────────────────────
        df["RSI_14"] = self._compute_rsi(df["Close"], period=14)

        # ─── Bollinger Bands ─────────────────────────────────
        bb_sma = df["Close"].rolling(window=20).mean()
        bb_std = df["Close"].rolling(window=20).std()
        df["Bollinger_Upper"] = bb_sma + 2 * bb_std
        df["Bollinger_Lower"] = bb_sma - 2 * bb_std
        df["Bollinger_Width"] = (df["Bollinger_Upper"] - df["Bollinger_Lower"]) / bb_sma

        # ─── ATR (Average True Range) ────────────────────────
        df["ATR_14"] = self._compute_atr(df, period=14)

        # ─── OBV (On-Balance Volume) ─────────────────────────
        df["OBV"] = self._compute_obv(df)

        # ─── VWAP ────────────────────────────────────────────
        df["VWAP"] = (df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()

        # ─── Stochastic Oscillator ───────────────────────────
        low_14 = df["Low"].rolling(window=14).min()
        high_14 = df["High"].rolling(window=14).max()
        df["Stochastic_K"] = 100 * (df["Close"] - low_14) / (high_14 - low_14 + 1e-10)
        df["Stochastic_D"] = df["Stochastic_K"].rolling(window=3).mean()

        # ─── ADX (Average Directional Index) ─────────────────
        df["ADX"] = self._compute_adx(df, period=14)

        self.indicators_computed = True
        return df

    @staticmethod
    def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Compute RSI (Relative Strength Index)."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Compute Average True Range."""
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(window=period).mean()

    @staticmethod
    def _compute_obv(df: pd.DataFrame) -> pd.Series:
        """Compute On-Balance Volume."""
        obv = pd.Series(0.0, index=df.index)
        for i in range(1, len(df)):
            if df["Close"].iloc[i] > df["Close"].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] + df["Volume"].iloc[i]
            elif df["Close"].iloc[i] < df["Close"].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] - df["Volume"].iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i - 1]
        return obv

    @staticmethod
    def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Compute Average Directional Index."""
        plus_dm = df["High"].diff()
        minus_dm = -df["Low"].diff()

        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ], axis=1).max(axis=1)

        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / (atr + 1e-10))
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / (atr + 1e-10))

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(window=period).mean()
        return adx

    def generate_signals(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate trading signals from computed indicators."""
        if df.empty:
            return {"signals": [], "overall": "no_data"}

        if not self.indicators_computed:
            df = self.compute_all_indicators(df)

        latest = df.iloc[-1]
        signals = []

        # ─── Moving Average Signals ──────────────────────────
        if latest["Close"] > latest.get("SMA_200", float("inf")):
            signals.append({"indicator": "SMA_200", "signal": "bullish", "detail": "Price above 200-day SMA"})
        elif not np.isnan(latest.get("SMA_200", float("nan"))):
            signals.append({"indicator": "SMA_200", "signal": "bearish", "detail": "Price below 200-day SMA"})

        # Golden/Death Cross
        if len(df) > 1:
            prev = df.iloc[-2]
            if (not np.isnan(latest.get("SMA_50", float("nan"))) and
                not np.isnan(latest.get("SMA_200", float("nan")))):
                if prev.get("SMA_50", 0) <= prev.get("SMA_200", 0) and latest["SMA_50"] > latest["SMA_200"]:
                    signals.append({"indicator": "Golden_Cross", "signal": "strong_bullish", "detail": "50-day SMA crossed above 200-day SMA"})
                elif prev.get("SMA_50", 0) >= prev.get("SMA_200", 0) and latest["SMA_50"] < latest["SMA_200"]:
                    signals.append({"indicator": "Death_Cross", "signal": "strong_bearish", "detail": "50-day SMA crossed below 200-day SMA"})

        # ─── RSI Signals ─────────────────────────────────────
        rsi = latest.get("RSI_14", 50)
        if not np.isnan(rsi):
            if rsi > 70:
                signals.append({"indicator": "RSI_14", "signal": "overbought", "detail": f"RSI at {rsi:.1f} (>70)"})
            elif rsi < 30:
                signals.append({"indicator": "RSI_14", "signal": "oversold", "detail": f"RSI at {rsi:.1f} (<30)"})
            else:
                signals.append({"indicator": "RSI_14", "signal": "neutral", "detail": f"RSI at {rsi:.1f}"})

        # ─── MACD Signals ────────────────────────────────────
        macd = latest.get("MACD", 0)
        macd_signal = latest.get("MACD_Signal", 0)
        if not np.isnan(macd) and not np.isnan(macd_signal):
            if macd > macd_signal:
                signals.append({"indicator": "MACD", "signal": "bullish", "detail": "MACD above signal line"})
            else:
                signals.append({"indicator": "MACD", "signal": "bearish", "detail": "MACD below signal line"})

        # ─── Bollinger Band Signals ──────────────────────────
        bb_upper = latest.get("Bollinger_Upper", float("inf"))
        bb_lower = latest.get("Bollinger_Lower", float("-inf"))
        if not np.isnan(bb_upper) and not np.isnan(bb_lower):
            if latest["Close"] > bb_upper:
                signals.append({"indicator": "Bollinger", "signal": "overbought", "detail": "Price above upper band"})
            elif latest["Close"] < bb_lower:
                signals.append({"indicator": "Bollinger", "signal": "oversold", "detail": "Price below lower band"})

        # ─── Stochastic Signals ──────────────────────────────
        stoch_k = latest.get("Stochastic_K", 50)
        if not np.isnan(stoch_k):
            if stoch_k > 80:
                signals.append({"indicator": "Stochastic", "signal": "overbought", "detail": f"Stochastic %K at {stoch_k:.1f}"})
            elif stoch_k < 20:
                signals.append({"indicator": "Stochastic", "signal": "oversold", "detail": f"Stochastic %K at {stoch_k:.1f}"})

        # ─── ADX Trend Strength ──────────────────────────────
        adx = latest.get("ADX", 0)
        if not np.isnan(adx):
            if adx > 25:
                signals.append({"indicator": "ADX", "signal": "trending", "detail": f"ADX at {adx:.1f} — strong trend"})
            else:
                signals.append({"indicator": "ADX", "signal": "ranging", "detail": f"ADX at {adx:.1f} — weak trend"})

        # ─── Overall Assessment ──────────────────────────────
        bullish = sum(1 for s in signals if s["signal"] in ("bullish", "strong_bullish", "oversold"))
        bearish = sum(1 for s in signals if s["signal"] in ("bearish", "strong_bearish", "overbought"))

        if bullish > bearish + 1:
            overall = "bullish"
        elif bearish > bullish + 1:
            overall = "bearish"
        else:
            overall = "neutral"

        return {
            "signals": signals,
            "overall": overall,
            "bullish_count": bullish,
            "bearish_count": bearish,
            "latest_price": float(latest["Close"]),
            "latest_volume": float(latest.get("Volume", 0)),
        }

    def full_analysis(self, ticker: str) -> Dict[str, Any]:
        """Full technical analysis for a ticker."""
        df = self.fetch_market_data(ticker)
        if df.empty:
            return {"error": f"No data for {ticker}"}

        df = self.compute_all_indicators(df)
        signals = self.generate_signals(df)

        # Price summary
        latest = df.iloc[-1]
        price_change_1d = (latest["Close"] / df.iloc[-2]["Close"] - 1) * 100 if len(df) > 1 else 0
        price_change_1m = (latest["Close"] / df.iloc[-22]["Close"] - 1) * 100 if len(df) > 22 else 0

        return {
            "ticker": ticker,
            "price": float(latest["Close"]),
            "change_1d": round(price_change_1d, 2),
            "change_1m": round(price_change_1m, 2),
            "indicators": {
                "RSI_14": float(latest.get("RSI_14", 0)),
                "MACD": float(latest.get("MACD", 0)),
                "ADX": float(latest.get("ADX", 0)),
                "SMA_50": float(latest.get("SMA_50", 0)),
                "SMA_200": float(latest.get("SMA_200", 0)),
            },
            "signals": signals,
            "dataframe_shape": df.shape,
        }
