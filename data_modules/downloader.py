"""
Dataset Downloader — Fetches all required datasets from HuggingFace, Kaggle, Roboflow, SEC.
"""
import argparse
import logging
import os
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def download_file(url: str, dest: Path, chunk_size: int = 8192, headers: dict = None) -> Path:
    """Download a file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info(f"Already exists: {dest}")
        return dest

    logger.info(f"Downloading {url} -> {dest}")
    req_headers = {"User-Agent": "VisionAgent/1.0 (research@example.com)"}
    if headers:
        req_headers.update(headers)
    resp = requests.get(url, stream=True, timeout=120, headers=req_headers)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            pbar.update(len(chunk))
    return dest


def download_huggingface_dataset(repo_id: str, local_dir: Path, max_samples: int = None):
    """Download a dataset from HuggingFace Hub."""
    try:
        from datasets import load_dataset

        local_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Loading HuggingFace dataset: {repo_id}")

        kwargs = {}
        if max_samples:
            kwargs["split"] = f"train[:{max_samples}]"

        ds = load_dataset(repo_id, **kwargs)
        save_path = local_dir / "dataset"
        ds.save_to_disk(str(save_path))
        logger.info(f"Saved to {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Failed to download {repo_id}: {e}")
        return None


def download_finmme():
    """Download FINMME dataset — 11K+ multimodal financial reasoning samples."""
    cfg = config.DATASETS["finmme"]
    return download_huggingface_dataset(cfg["repo_id"], cfg["local_dir"])


def download_finfact():
    """Download FinFact dataset — financial claim fact-checking."""
    cfg = config.DATASETS["finfact"]
    return download_huggingface_dataset(cfg["repo_id"], cfg["local_dir"])


def download_chartqa():
    """Download ChartQA dataset — chart question-answering."""
    cfg = config.DATASETS["chartqa"]
    return download_huggingface_dataset(cfg["repo_id"], cfg["local_dir"])


def download_candlestick_kaggle():
    """Download candlestick pattern dataset from Kaggle."""
    cfg = config.DATASETS["candlestick_kaggle"]
    local_dir = cfg["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Downloading Kaggle candlestick pattern dataset...")
        os.system(
            f"kaggle datasets download -d {cfg['dataset_id']} "
            f"-p {local_dir} --unzip"
        )
        logger.info(f"Kaggle dataset saved to {local_dir}")
    except Exception as e:
        logger.warning(f"Kaggle download failed (API key needed): {e}")
        logger.info("Please download manually from: https://www.kaggle.com/datasets/mineshjethva/candle-stick-patterns")
    return local_dir


def download_sec_edgar(years: list = None):
    """Download SEC EDGAR financial statement data sets."""
    if years is None:
        years = [2023, 2024]

    cfg = config.DATASETS["sec_edgar"]
    local_dir = cfg["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)

    base = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"
    downloaded = []

    for year in years:
        for quarter in range(1, 5):
            fname = f"{year}q{quarter}.zip"
            url = f"{base}/{fname}"
            dest = local_dir / fname

            try:
                download_file(url, dest)
                # Extract
                extract_dir = local_dir / f"{year}q{quarter}"
                if not extract_dir.exists():
                    with zipfile.ZipFile(dest, "r") as zf:
                        zf.extractall(extract_dir)
                downloaded.append(extract_dir)
            except Exception as e:
                logger.warning(f"Could not download {fname}: {e}")

    return downloaded


def download_candlestick_roboflow():
    """Setup instructions for Roboflow candlestick datasets."""
    cfg = config.DATASETS["candlestick_roboflow"]
    local_dir = cfg["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)

    instructions = local_dir / "DOWNLOAD_INSTRUCTIONS.md"
    instructions.write_text(
        "# Roboflow Candlestick Datasets\n\n"
        "These datasets require a Roboflow account and API key.\n\n"
        "## Option 1: Roboflow Python SDK\n"
        "```python\n"
        "from roboflow import Roboflow\n"
        "rf = Roboflow(api_key='YOUR_API_KEY')\n\n"
        "# Chart pattern dataset\n"
        "project = rf.workspace('space307').project('chart-ct0xd')\n"
        "dataset = project.version(41).download('yolov8')\n\n"
        "# Candlestick pattern detection\n"
        "project = rf.workspace('candlestickpatterndataset').project('candle-stick-pattern-detection')\n"
        "dataset = project.version(1).download('yolov8')\n"
        "```\n\n"
        "## Option 2: Manual Download\n"
        f"1. {cfg['urls'][0]}\n"
        f"2. {cfg['urls'][1]}\n\n"
        "Download in YOLOv8 format and place in this directory.\n"
    )
    logger.info(f"Roboflow download instructions saved to {instructions}")
    return local_dir


def download_nse_annual_report():
    """Download sample NSE annual report (HDFC/Adani example)."""
    local_dir = config.RAW_DATA_DIR / "nse_reports"
    local_dir.mkdir(parents=True, exist_ok=True)

    # Example: Adani Ports annual report (publicly available)
    url = "https://nsearchives.nseindia.com/corporate/ADANIPORTS_17072023235422_AnnualReportintimation.pdf"
    dest = local_dir / "ADANIPORTS_annual_report_2023.pdf"

    try:
        download_file(url, dest)
    except Exception as e:
        logger.warning(f"NSE report download failed: {e}")
        logger.info("NSE downloads may require browser access. Save PDFs manually to: " + str(local_dir))
    return local_dir


def generate_synthetic_financial_data():
    """Generate synthetic financial data for testing when real data is unavailable."""
    import numpy as np
    import pandas as pd

    logger.info("Generating synthetic financial data for development/testing...")
    synth_dir = config.PROCESSED_DATA_DIR / "synthetic"
    synth_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)

    # Generate synthetic OHLCV data
    dates = pd.date_range("2020-01-01", periods=1000, freq="B")
    price = 1000.0
    prices = []
    for _ in range(len(dates)):
        change = np.random.randn() * 20
        open_p = price
        close_p = price + change
        high_p = max(open_p, close_p) + abs(np.random.randn() * 10)
        low_p = min(open_p, close_p) - abs(np.random.randn() * 10)
        volume = int(np.random.lognormal(15, 1))
        prices.append([open_p, high_p, low_p, close_p, volume])
        price = close_p

    ohlcv = pd.DataFrame(prices, index=dates, columns=["Open", "High", "Low", "Close", "Volume"])
    ohlcv.to_csv(synth_dir / "synthetic_ohlcv.csv")

    # Generate synthetic financial statements
    years = list(range(2015, 2025))
    fundamentals = pd.DataFrame({
        "Year": years,
        "Revenue": np.cumsum(np.random.uniform(5000, 15000, len(years))) + 50000,
        "EBITDA": np.cumsum(np.random.uniform(1000, 5000, len(years))) + 15000,
        "Net_Income": np.cumsum(np.random.uniform(500, 3000, len(years))) + 8000,
        "Total_Assets": np.cumsum(np.random.uniform(10000, 30000, len(years))) + 200000,
        "Total_Debt": np.cumsum(np.random.uniform(2000, 8000, len(years))) + 50000,
        "Equity": np.cumsum(np.random.uniform(5000, 15000, len(years))) + 100000,
    })
    fundamentals["EPS"] = fundamentals["Net_Income"] / 1000
    fundamentals["PE_Ratio"] = ohlcv["Close"].iloc[-1] / fundamentals["EPS"]
    fundamentals["ROE"] = fundamentals["Net_Income"] / fundamentals["Equity"]
    fundamentals["Debt_to_Equity"] = fundamentals["Total_Debt"] / fundamentals["Equity"]
    fundamentals.to_csv(synth_dir / "synthetic_fundamentals.csv", index=False)

    logger.info(f"Synthetic data saved to {synth_dir}")
    return synth_dir


def download_all(max_hf_samples: int = None):
    """Download all available datasets."""
    logger.info("=" * 60)
    logger.info("Starting full dataset download pipeline")
    logger.info("=" * 60)

    results = {}

    # HuggingFace datasets
    for name, func in [("finmme", download_finmme), ("finfact", download_finfact), ("chartqa", download_chartqa)]:
        try:
            results[name] = func()
            logger.info(f"✓ {name} downloaded successfully")
        except Exception as e:
            logger.error(f"✗ {name} failed: {e}")
            results[name] = None

    # Kaggle
    try:
        results["candlestick_kaggle"] = download_candlestick_kaggle()
        logger.info("✓ candlestick_kaggle downloaded")
    except Exception as e:
        logger.error(f"✗ candlestick_kaggle failed: {e}")

    # SEC EDGAR
    try:
        results["sec_edgar"] = download_sec_edgar()
        logger.info("✓ sec_edgar downloaded")
    except Exception as e:
        logger.error(f"✗ sec_edgar failed: {e}")

    # Roboflow instructions
    results["candlestick_roboflow"] = download_candlestick_roboflow()

    # NSE reports
    try:
        results["nse_reports"] = download_nse_annual_report()
    except Exception as e:
        logger.error(f"✗ nse_reports failed: {e}")

    # Always generate synthetic data as fallback
    results["synthetic"] = generate_synthetic_financial_data()

    logger.info("=" * 60)
    logger.info("Download pipeline complete")
    for name, result in results.items():
        status = "✓" if result else "✗"
        logger.info(f"  {status} {name}: {result}")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download datasets for Vision-Agent")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--finmme", action="store_true")
    parser.add_argument("--finfact", action="store_true")
    parser.add_argument("--chartqa", action="store_true")
    parser.add_argument("--kaggle", action="store_true")
    parser.add_argument("--sec", action="store_true")
    parser.add_argument("--roboflow", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--nse", action="store_true")

    args = parser.parse_args()

    if args.all:
        download_all()
    else:
        if args.finmme:
            download_finmme()
        if args.finfact:
            download_finfact()
        if args.chartqa:
            download_chartqa()
        if args.kaggle:
            download_candlestick_kaggle()
        if args.sec:
            download_sec_edgar()
        if args.roboflow:
            download_candlestick_roboflow()
        if args.synthetic:
            generate_synthetic_financial_data()
        if args.nse:
            download_nse_annual_report()
