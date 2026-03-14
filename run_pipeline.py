"""
Vision-Agent Main Pipeline Runner

Run the full multi-agent financial analysis pipeline.

Usage:
    # Full analysis for a company
    python run_pipeline.py --company HDFC.NS --mode full

    # Quick analysis (technical + fundamental, no chart images)
    python run_pipeline.py --company AAPL --mode quick

    # Technical analysis only
    python run_pipeline.py --company TSLA --mode technical

    # Fundamental analysis only
    python run_pipeline.py --company MSFT --mode fundamental

    # Analyze with chart images
    python run_pipeline.py --company HDFC.NS --mode full --charts path/to/chart1.png path/to/chart2.png

    # Analyze with annual report
    python run_pipeline.py --company HDFC.NS --mode full --report path/to/annual_report.pdf

    # Batch analysis
    python run_pipeline.py --batch AAPL MSFT GOOGL TSLA --mode quick

    # Generate synthetic data and demo
    python run_pipeline.py --demo
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.OUTPUT_DIR / "pipeline.log"),
    ],
)
logger = logging.getLogger("VisionAgent")


def run_analysis(args):
    """Run the multi-agent analysis pipeline."""
    from agents.orchestrator import AgentOrchestrator

    orchestrator = AgentOrchestrator()

    # Prepare chart images
    chart_images = None
    if args.charts:
        from PIL import Image
        chart_images = [Image.open(p).convert("RGB") for p in args.charts if Path(p).exists()]
        logger.info(f"Loaded {len(chart_images)} chart images")

    # Prepare chart sequence for TS-ViT
    chart_sequence = None
    if args.generate_sequence:
        logger.info("Generating chart sequence from market data...")
        from analytics.technical_analyzer import TechnicalAnalyzer
        from analytics.time_series_vit import ChartSequenceBuilder

        ta = TechnicalAnalyzer()
        df = ta.fetch_market_data(args.company, period="1y")
        if not df.empty:
            builder = ChartSequenceBuilder(sequence_length=10)
            images = builder.build_from_ohlcv(df, window_size=30, step_size=5)
            if images:
                chart_sequence = builder.images_to_tensor(images)
                logger.info(f"Generated sequence: {chart_sequence.shape}")

    # Run analysis
    result = orchestrator.analyze(
        company=args.company,
        chart_images=chart_images,
        chart_sequence=chart_sequence,
        annual_report_path=args.report,
        mode=args.mode,
    )

    # Save results
    report_path = orchestrator.save_report(result)

    # Generate HTML report
    if args.html:
        from utils.visualize import generate_report_html
        html_path = config.OUTPUT_DIR / f"report_{args.company}_{result['timestamp'][:10]}.html"
        generate_report_html(result, save_path=html_path)

    # Generate technical dashboard
    if args.dashboard:
        from analytics.technical_analyzer import TechnicalAnalyzer
        from utils.visualize import plot_technical_dashboard

        ta = TechnicalAnalyzer()
        df = ta.fetch_market_data(args.company, period="1y")
        if not df.empty:
            df = ta.compute_all_indicators(df)
            dash_path = config.OUTPUT_DIR / f"dashboard_{args.company}.png"
            plot_technical_dashboard(df, title=f"{args.company} Technical Dashboard", save_path=dash_path)

    return result


def run_batch(args):
    """Run batch analysis for multiple companies."""
    from agents.orchestrator import AgentOrchestrator

    orchestrator = AgentOrchestrator()
    results = orchestrator.batch_analyze(args.batch, mode=args.mode)

    # Summary table
    logger.info("\n" + "="*80)
    logger.info("BATCH ANALYSIS SUMMARY")
    logger.info("="*80)
    logger.info(f"{'Company':<12} {'Signal':<10} {'Confidence':<12} {'Risk':<12}")
    logger.info("-"*46)

    for r in results:
        if "error" in r:
            logger.info(f"{r['company']:<12} ERROR: {r['error']}")
        else:
            logger.info(
                f"{r['company']:<12} "
                f"{r['final_signal'].upper():<10} "
                f"{r['final_confidence']:.0%}{'':<8} "
                f"{r.get('risk_assessment', {}).get('risk_level', 'N/A'):<12}"
            )
    logger.info("="*80)

    # Save batch results
    batch_path = config.OUTPUT_DIR / "batch_analysis.json"
    with open(batch_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Batch results saved to {batch_path}")

    return results


def run_demo(args):
    """Run a demo analysis with synthetic data."""
    logger.info("="*60)
    logger.info("VISION-AGENT DEMO")
    logger.info("="*60)

    # Generate synthetic data
    logger.info("\n[1/4] Generating synthetic financial data...")
    from data_modules.downloader import generate_synthetic_financial_data
    generate_synthetic_financial_data()

    # Generate a sample chart
    logger.info("\n[2/4] Generating sample candlestick chart...")
    from data_modules.loaders import SyntheticFinancialDataset
    from utils.visualize import plot_candlestick_chart

    synth = SyntheticFinancialDataset("ohlcv")
    if len(synth) > 0:
        df = synth.to_dataframe()
        chart_path = config.OUTPUT_DIR / "demo_chart.png"
        chart_img = plot_candlestick_chart(
            df.tail(60),
            title="Sample Candlestick Chart (Synthetic)",
            save_path=chart_path,
        )
        logger.info(f"Chart saved to {chart_path}")

    # Run technical analysis on synthetic data
    logger.info("\n[3/4] Running technical analysis on synthetic data...")
    from analytics.technical_analyzer import TechnicalAnalyzer

    ta = TechnicalAnalyzer()
    if len(synth) > 0:
        df_with_indicators = ta.compute_all_indicators(df)
        signals = ta.generate_signals(df_with_indicators)

        logger.info(f"Technical Signal: {signals['overall'].upper()}")
        logger.info(f"Bullish Signals: {signals['bullish_count']}")
        logger.info(f"Bearish Signals: {signals['bearish_count']}")
        for sig in signals["signals"]:
            logger.info(f"  • {sig['indicator']}: {sig['signal']} — {sig['detail']}")

        # Generate dashboard
        from utils.visualize import plot_technical_dashboard
        dash_path = config.OUTPUT_DIR / "demo_dashboard.png"
        plot_technical_dashboard(df_with_indicators.tail(200), title="Demo Technical Dashboard", save_path=dash_path)

    # Cross-modal correlation demo
    logger.info("\n[4/4] Demonstrating cross-modal correlation...")
    from analytics.correlation import CrossModalCorrelation, VisualSignal, FundamentalSignal

    correlator = CrossModalCorrelation(use_neural=False)

    visual_signals = [
        VisualSignal("candlestick_pattern", "Bullish Engulfing", "bullish", 0.85),
        VisualSignal("technical_indicator", "RSI Oversold at 28", "bullish", 0.75),
        VisualSignal("chart_trend", "Golden Cross formed", "bullish", 0.90),
    ]

    fundamental_signals = [
        FundamentalSignal("earnings", "EBITDA grew 15% YoY", "positive", 15.0),
        FundamentalSignal("ratio_change", "P/E ratio at 12 (below sector avg)", "positive", 25.0),
        FundamentalSignal("announcement", "Debt/Equity increased to 1.8", "negative", -20.0),
    ]

    correlations = correlator.correlate(visual_signals, fundamental_signals)
    report = correlator.synthesize_report(correlations, "DEMO_COMPANY")

    logger.info(f"\nCorrelation Report:")
    logger.info(f"  Overall Signal: {report['overall_signal'].upper()}")
    logger.info(f"  Confidence: {report['confidence']:.0%}")
    logger.info(f"  Confirming: {report['confirming_signals']}")
    logger.info(f"  Contradicting: {report['contradicting_signals']}")
    logger.info(f"  Independent: {report['independent_signals']}")

    for c in report["correlations"][:5]:
        logger.info(f"  • [{c['alignment'].upper()}] {c['visual']} ↔ {c['fundamental']} (score: {c['score']:.2f})")

    # Generate HTML report for demo
    from utils.visualize import generate_report_html
    demo_report = {
        "company": "DEMO_COMPANY",
        "timestamp": "2026-03-09",
        "final_signal": report["overall_signal"],
        "final_confidence": report["confidence"],
        "investment_thesis": report["summary"],
        "risk_assessment": {"risk_level": "Moderate", "risk_score": 40, "risk_factors": ["Demo mode — using synthetic data"]},
        "recommendations": [
            "This is a demonstration of Vision-Agent capabilities",
            "Run with --company TICKER for real analysis",
            f"Correlation signal: {report['overall_signal'].upper()} ({report['confidence']:.0%})",
        ],
        "duration_seconds": 0,
    }
    html_path = config.OUTPUT_DIR / "demo_report.html"
    generate_report_html(demo_report, save_path=html_path)

    logger.info(f"\n{'='*60}")
    logger.info("DEMO COMPLETE!")
    logger.info(f"Output files in: {config.OUTPUT_DIR}")
    logger.info(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Vision-Agent: Multimodal Financial Analysis Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("--company", type=str, help="Company ticker (e.g., HDFC.NS, AAPL)")
    parser.add_argument("--mode", choices=["full", "quick", "technical", "fundamental"], default="quick",
                        help="Analysis mode")
    parser.add_argument("--charts", nargs="+", help="Paths to chart images")
    parser.add_argument("--report", type=str, help="Path to annual report PDF")
    parser.add_argument("--batch", nargs="+", help="Multiple tickers for batch analysis")
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic data")
    parser.add_argument("--html", action="store_true", default=True, help="Generate HTML report")
    parser.add_argument("--dashboard", action="store_true", default=True, help="Generate technical dashboard")
    parser.add_argument("--generate-sequence", action="store_true", help="Generate TS-ViT chart sequence")

    args = parser.parse_args()

    if args.demo:
        run_demo(args)
    elif args.batch:
        run_batch(args)
    elif args.company:
        run_analysis(args)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python run_pipeline.py --demo")
        print("  python run_pipeline.py --company AAPL --mode quick")
        print("  python run_pipeline.py --company HDFC.NS --mode full")
        print("  python run_pipeline.py --batch AAPL MSFT GOOGL --mode quick")


if __name__ == "__main__":
    main()
