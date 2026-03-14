"""
Visualization Utilities — Chart generation, heatmaps, and report visualization.
"""
import html as html_mod
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_candlestick_chart(
    df: pd.DataFrame,
    title: str = "Price Chart",
    save_path: Optional[Path] = None,
    figsize: tuple = (14, 8),
    show_volume: bool = True,
):
    """Generate a candlestick chart from OHLCV data."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(
        2 if show_volume else 1, 1,
        figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1]} if show_volume else None,
        sharex=True,
    )

    if not show_volume:
        axes = [axes]
    ax = axes[0]

    for i, (idx, row) in enumerate(df.iterrows()):
        color = "#26a69a" if row["Close"] >= row["Open"] else "#ef5350"
        ax.plot([i, i], [row["Low"], row["High"]], color=color, linewidth=0.5)
        ax.plot([i, i], [min(row["Open"], row["Close"]), max(row["Open"], row["Close"])],
                color=color, linewidth=3)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)

    if show_volume and "Volume" in df.columns:
        ax_vol = axes[1]
        colors = ["#26a69a" if c >= o else "#ef5350"
                  for c, o in zip(df["Close"], df["Open"])]
        ax_vol.bar(range(len(df)), df["Volume"], color=colors, alpha=0.7)
        ax_vol.set_ylabel("Volume")
        ax_vol.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info(f"Chart saved to {save_path}")

    plt.close(fig)

    if save_path:
        from PIL import Image
        return Image.open(str(save_path))
    return None


def plot_technical_dashboard(
    df: pd.DataFrame,
    title: str = "Technical Dashboard",
    save_path: Optional[Path] = None,
):
    """Generate a multi-panel technical analysis dashboard."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1, 1, 1]})

    # Panel 1: Price + Moving Averages + Bollinger Bands
    ax = axes[0]
    ax.plot(df.index, df["Close"], label="Close", color="#333333", linewidth=1)

    for ma, color in [("SMA_20", "#2196F3"), ("SMA_50", "#FF9800"), ("SMA_200", "#9C27B0")]:
        if ma in df.columns:
            ax.plot(df.index, df[ma], label=ma, color=color, alpha=0.7)

    if "Bollinger_Upper" in df.columns and "Bollinger_Lower" in df.columns:
        ax.fill_between(df.index, df["Bollinger_Upper"], df["Bollinger_Lower"],
                        alpha=0.1, color="#2196F3", label="Bollinger Bands")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Volume
    ax = axes[1]
    if "Volume" in df.columns:
        colors = ["#26a69a" if c >= o else "#ef5350"
                  for c, o in zip(df["Close"], df["Open"])]
        ax.bar(df.index, df["Volume"], color=colors, alpha=0.7)
    ax.set_ylabel("Volume")
    ax.grid(True, alpha=0.3)

    # Panel 3: RSI
    ax = axes[2]
    if "RSI_14" in df.columns:
        ax.plot(df.index, df["RSI_14"], color="#6200EA", linewidth=1)
        ax.axhline(y=70, color="red", linestyle="--", alpha=0.5, label="Overbought (70)")
        ax.axhline(y=30, color="green", linestyle="--", alpha=0.5, label="Oversold (30)")
        ax.fill_between(df.index, 70, df["RSI_14"], where=df["RSI_14"] >= 70,
                        alpha=0.3, color="red")
        ax.fill_between(df.index, 30, df["RSI_14"], where=df["RSI_14"] <= 30,
                        alpha=0.3, color="green")
    ax.set_ylabel("RSI")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: MACD
    ax = axes[3]
    if "MACD" in df.columns:
        ax.plot(df.index, df["MACD"], label="MACD", color="#2196F3")
        if "MACD_Signal" in df.columns:
            ax.plot(df.index, df["MACD_Signal"], label="Signal", color="#FF5722")
        if "MACD_Histogram" in df.columns:
            colors = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_Histogram"]]
            ax.bar(df.index, df["MACD_Histogram"], color=colors, alpha=0.5)
    ax.set_ylabel("MACD")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info(f"Dashboard saved to {save_path}")

    plt.close(fig)


def plot_fundamental_radar(
    scores: Dict[str, float],
    title: str = "Fundamental Score",
    save_path: Optional[Path] = None,
):
    """Generate a radar chart of fundamental scores."""
    import matplotlib.pyplot as plt

    labels = list(scores.keys())
    values = list(scores.values())

    # Close the radar chart
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + [values[0]]
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.plot(angles_closed, values_closed, "o-", linewidth=2)
    ax.fill(angles_closed, values_closed, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles), labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.grid(True)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")

    plt.close(fig)


def _esc(text):
    """Escape text for safe HTML insertion."""
    return html_mod.escape(str(text)) if text else ""


def generate_report_html(
    analysis: Dict[str, Any],
    save_path: Optional[Path] = None,
) -> str:
    """Generate a comprehensive HTML report from analysis results."""
    company = _esc(analysis.get("company", "Unknown"))
    signal = analysis.get("final_signal", "unknown")
    confidence = analysis.get("final_confidence", 0)
    thesis = _esc(analysis.get("investment_thesis", ""))
    risk = analysis.get("risk_assessment", {})
    recs = analysis.get("recommendations", [])
    agents = analysis.get("agents", {})

    signal_colors = {"bullish": "#4CAF50", "bearish": "#F44336", "neutral": "#FF9800"}
    signal_color = signal_colors.get(signal, "#9E9E9E")

    # --- Recommendations ---
    recs_html = "\n".join(f"<li>{_esc(r)}</li>" for r in recs)

    # --- Technical Indicators Section ---
    tech_section = ""
    tech_data = agents.get("technical", {})
    if isinstance(tech_data, dict):
        tech_details = tech_data.get("details", {})
        ti = tech_details.get("technical_indicators", {})
        indicators = ti.get("indicators", {})
        signals_data = ti.get("signals", {})
        tech_signals = signals_data.get("signals", [])

        if indicators or tech_signals:
            ind_rows = ""
            for k, v in indicators.items():
                if v and not (isinstance(v, float) and v == 0):
                    ind_rows += f"<tr><td>{_esc(k)}</td><td><strong>{v:.4f}</strong></td></tr>\n"

            sig_rows = ""
            for s in tech_signals:
                sig_class = "sig-bullish" if s.get("signal") in ("bullish", "strong_bullish", "oversold") else \
                            "sig-bearish" if s.get("signal") in ("bearish", "strong_bearish", "overbought") else "sig-neutral"
                sig_rows += (
                    f'<tr><td>{_esc(s.get("indicator", ""))}</td>'
                    f'<td><span class="{sig_class}">{_esc(s.get("signal", ""))}</span></td>'
                    f'<td>{_esc(s.get("detail", ""))}</td></tr>\n'
                )

            price_info = ""
            if ti.get("price"):
                price_info = f'<p class="price-display">Current Price: <strong>${ti["price"]:.2f}</strong>'
                if ti.get("change_1d"):
                    chg_color = "#4CAF50" if ti["change_1d"] >= 0 else "#F44336"
                    price_info += f' <span style="color:{chg_color}">({ti["change_1d"]:+.2f}% 1D)</span>'
                if ti.get("change_1m"):
                    chg_color = "#4CAF50" if ti["change_1m"] >= 0 else "#F44336"
                    price_info += f' <span style="color:{chg_color}">({ti["change_1m"]:+.2f}% 1M)</span>'
                price_info += "</p>"

            tech_section = f"""
    <div class="section">
        <h2>&#128200; Technical Analysis</h2>
        {price_info}
        <div class="grid-2">
            <div>
                <h3>Key Indicators</h3>
                <table class="data-table"><thead><tr><th>Indicator</th><th>Value</th></tr></thead>
                <tbody>{ind_rows}</tbody></table>
            </div>
            <div>
                <h3>Signals ({signals_data.get('overall', 'N/A').upper()})</h3>
                <table class="data-table"><thead><tr><th>Indicator</th><th>Signal</th><th>Detail</th></tr></thead>
                <tbody>{sig_rows}</tbody></table>
            </div>
        </div>
    </div>"""

    # --- Fundamental Analysis Section ---
    fund_section = ""
    fund_data = agents.get("fundamental", {})
    if isinstance(fund_data, dict):
        fund_details = fund_data.get("details", {})
        mf = fund_details.get("market_fundamentals", {})
        scoring = mf.get("scoring", {})
        ratios = scoring.get("ratios", {})
        growth = mf.get("growth", {})

        if ratios or scoring:
            ratio_rows = ""
            for k, v in ratios.items():
                if v is not None:
                    fmt = f"{v:.4f}" if isinstance(v, float) and abs(v) < 100 else f"{v:,.0f}"
                    ratio_rows += f"<tr><td>{_esc(k)}</td><td><strong>{fmt}</strong></td></tr>\n"

            growth_rows = ""
            for metric, data in growth.items():
                if isinstance(data, dict):
                    trend_cls = "sig-bullish" if data.get("trend") == "growing" else "sig-bearish"
                    growth_rows += (
                        f'<tr><td>{_esc(metric)}</td>'
                        f'<td>{data.get("yoy_growth", 0):.1f}%</td>'
                        f'<td><span class="{trend_cls}">{_esc(data.get("trend", ""))}</span></td></tr>\n'
                    )

            score_badge = ""
            if scoring.get("score"):
                score_val = scoring["score"]
                score_cls = "sig-bullish" if score_val >= 65 else "sig-bearish" if score_val < 40 else "sig-neutral"
                score_badge = f'<p>Fundamental Score: <span class="{score_cls}" style="font-size:24px;padding:4px 16px;">{score_val:.0f}/100 ({_esc(scoring.get("rating", ""))})</span></p>'

            fund_section = f"""
    <div class="section">
        <h2>&#128176; Fundamental Analysis</h2>
        {score_badge}
        <div class="grid-2">
            <div>
                <h3>Financial Ratios</h3>
                <table class="data-table"><thead><tr><th>Metric</th><th>Value</th></tr></thead>
                <tbody>{ratio_rows}</tbody></table>
            </div>
            <div>
                <h3>Growth Trends</h3>
                <table class="data-table"><thead><tr><th>Metric</th><th>YoY Growth</th><th>Trend</th></tr></thead>
                <tbody>{growth_rows}</tbody></table>
            </div>
        </div>
    </div>"""

    # --- Cross-Modal Correlation Section ---
    corr_section = ""
    synth_data = agents.get("synthesis", {})
    if isinstance(synth_data, dict):
        corr = synth_data.get("details", {}).get("cross_modal_correlation", {})
        if corr:
            corr_rows = ""
            for c in corr.get("correlations", [])[:8]:
                align_cls = "sig-bullish" if c["alignment"] == "confirming" else \
                            "sig-bearish" if c["alignment"] == "contradicting" else "sig-neutral"
                corr_rows += (
                    f'<tr><td>{_esc(c.get("visual", ""))}</td>'
                    f'<td>{_esc(c.get("fundamental", ""))}</td>'
                    f'<td><span class="{align_cls}">{_esc(c["alignment"])}</span></td>'
                    f'<td>{c.get("score", 0):.2f}</td></tr>\n'
                )

            corr_section = f"""
    <div class="section">
        <h2>&#128279; Cross-Modal Correlation</h2>
        <div class="grid-3">
            <div class="stat-card"><div class="stat-value">{corr.get('confirming_signals', 0)}</div>
            <div class="stat-label">Confirming</div></div>
            <div class="stat-card"><div class="stat-value">{corr.get('contradicting_signals', 0)}</div>
            <div class="stat-label">Contradicting</div></div>
            <div class="stat-card"><div class="stat-value">{corr.get('independent_signals', 0)}</div>
            <div class="stat-label">Independent</div></div>
        </div>
        <table class="data-table"><thead><tr><th>Visual Signal</th><th>Fundamental Signal</th><th>Alignment</th><th>Score</th></tr></thead>
        <tbody>{corr_rows}</tbody></table>
    </div>"""

    # --- Agent Summary Section ---
    agent_cards = ""
    for agent_key, label in [("technical", "Chart Technician"), ("fundamental", "Fundamental Analyst"), ("synthesis", "Lead Researcher")]:
        a = agents.get(agent_key, {})
        if isinstance(a, dict) and a.get("signal"):
            a_color = signal_colors.get(a.get("signal", ""), "#9E9E9E")
            agent_cards += f"""
            <div class="agent-card">
                <h4>{_esc(label)}</h4>
                <span class="signal-badge" style="background:{a_color}">{_esc(a.get('signal', '').upper())}</span>
                <p class="agent-conf">{a.get('confidence', 0):.0%} confidence</p>
                <p class="agent-summary">{_esc(a.get('summary', '')[:200])}</p>
            </div>"""

    agents_section = f"""
    <div class="section">
        <h2>&#129302; Agent Reasoning Chain</h2>
        <div class="grid-3">{agent_cards}</div>
    </div>""" if agent_cards else ""

    # --- Assemble Full Report ---
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vision-Agent Analysis: {company}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; max-width: 1100px;
                margin: 0 auto; padding: 20px; background: #f0f2f5; color: #1a1a2e; line-height: 1.6; }}
        .header {{ background: linear-gradient(135deg, #0d1b2a, #1b2838, #1a237e); color: white;
                   padding: 40px; border-radius: 16px; margin-bottom: 20px; position: relative; overflow: hidden; }}
        .header::before {{ content: ''; position: absolute; top: -50%; right: -30%; width: 60%; height: 200%;
                          background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 70%); }}
        .header h1 {{ font-size: 28px; font-weight: 700; letter-spacing: -0.5px; }}
        .header h2 {{ color: #a8b2d1; border: none; font-size: 20px; margin: 8px 0 16px; font-weight: 400; }}
        .signal-main {{ display: inline-block; background: {signal_color}; color: white; padding: 10px 28px;
                       border-radius: 24px; font-weight: 700; font-size: 20px; letter-spacing: 1px; box-shadow: 0 4px 12px rgba(0,0,0,0.3); }}
        .signal-badge {{ display: inline-block; padding: 4px 14px; border-radius: 12px; color: white;
                        font-weight: 600; font-size: 13px; }}
        .section {{ background: white; padding: 24px 28px; margin: 16px 0; border-radius: 12px;
                   box-shadow: 0 1px 3px rgba(0,0,0,0.08); border: 1px solid #e8ecf0; }}
        h2 {{ color: #1a237e; font-size: 18px; margin-bottom: 16px; padding-bottom: 8px;
             border-bottom: 2px solid #e8ecf0; }}
        h3 {{ color: #37474f; font-size: 15px; margin: 12px 0 8px; }}
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }}
        .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
        .data-table th {{ background: #f8f9fa; padding: 8px 12px; text-align: left; font-weight: 600;
                         color: #546e7a; border-bottom: 2px solid #e0e0e0; }}
        .data-table td {{ padding: 8px 12px; border-bottom: 1px solid #f0f0f0; }}
        .data-table tr:hover {{ background: #fafbfc; }}
        .confidence-bar {{ background: #e8ecf0; border-radius: 12px; height: 24px; margin: 12px 0; overflow: hidden; }}
        .confidence-fill {{ background: {signal_color}; height: 100%; border-radius: 12px;
                           text-align: center; color: white; font-size: 12px; font-weight: 600; line-height: 24px;
                           transition: width 0.8s ease; }}
        .risk-badge {{ display: inline-block; padding: 6px 16px; border-radius: 8px; font-weight: 600; font-size: 14px; }}
        .risk-Low {{ background: #E8F5E9; color: #2E7D32; }}
        .risk-Moderate {{ background: #FFF3E0; color: #E65100; }}
        .risk-High {{ background: #FFEBEE; color: #C62828; }}
        .risk-Very.High {{ background: #FFCDD2; color: #B71C1C; }}
        .sig-bullish {{ color: #2E7D32; font-weight: 600; background: #E8F5E9; padding: 2px 8px; border-radius: 4px; }}
        .sig-bearish {{ color: #C62828; font-weight: 600; background: #FFEBEE; padding: 2px 8px; border-radius: 4px; }}
        .sig-neutral {{ color: #E65100; font-weight: 600; background: #FFF3E0; padding: 2px 8px; border-radius: 4px; }}
        .stat-card {{ text-align: center; padding: 16px; background: #f8f9fa; border-radius: 10px; border: 1px solid #e8ecf0; }}
        .stat-value {{ font-size: 28px; font-weight: 700; color: #1a237e; }}
        .stat-label {{ font-size: 12px; color: #78909c; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }}
        .agent-card {{ padding: 16px; background: #f8f9fa; border-radius: 10px; border: 1px solid #e8ecf0; }}
        .agent-card h4 {{ color: #1a237e; margin-bottom: 8px; }}
        .agent-conf {{ color: #78909c; font-size: 13px; margin: 6px 0; }}
        .agent-summary {{ font-size: 12px; color: #546e7a; line-height: 1.5; }}
        .price-display {{ font-size: 16px; margin-bottom: 12px; }}
        ol, ul {{ padding-left: 20px; margin: 8px 0; }}
        li {{ margin: 6px 0; }}
        .footer {{ text-align: center; color: #9e9e9e; font-size: 11px; padding: 20px; }}
        @media (max-width: 768px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Vision-Agent Analysis Report</h1>
        <h2>{company}</h2>
        <span class="signal-main">{signal.upper()}</span>
        <p style="margin-top: 16px; color: #a8b2d1; font-size: 14px;">
            Generated: {_esc(analysis.get('timestamp', 'N/A'))} | Duration: {analysis.get('duration_seconds', 0):.1f}s
        </p>
    </div>

    <div class="section">
        <h2>&#127919; Investment Thesis</h2>
        <p style="font-size: 15px; line-height: 1.7;">{thesis}</p>
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {confidence*100:.0f}%;">{confidence:.0%} Confidence</div>
        </div>
    </div>

    <div class="section">
        <h2>&#9888;&#65039; Risk Assessment</h2>
        <span class="risk-badge risk-{_esc(risk.get('risk_level', 'Moderate'))}">{_esc(risk.get('risk_level', 'N/A'))} Risk (Score: {risk.get('risk_score', 0)}/100)</span>
        <ul style="margin-top: 12px;">
            {"".join(f"<li>{_esc(f)}</li>" for f in risk.get("risk_factors", []))}
        </ul>
    </div>

    {tech_section}
    {fund_section}
    {corr_section}
    {agents_section}

    <div class="section">
        <h2>&#9989; Recommendations</h2>
        <ol>{recs_html}</ol>
    </div>

    <div class="footer">
        <p>Generated by <strong>Vision-Agent Framework</strong> &mdash; Multimodal Financial Analysis with AI Agents</p>
        <p>Chart Technician &bull; Fundamental Analyst &bull; Lead Researcher &bull; Cross-Modal Correlation Engine</p>
    </div>
</body>
</html>"""

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(html)
        logger.info(f"HTML report saved to {save_path}")

    return html
