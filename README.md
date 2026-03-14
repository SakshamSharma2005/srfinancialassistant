# Vision-Agent: Multimodal Financial Analysis Framework

A hybrid multimodal AI system that acts as an expert financial researcher — reading charts, 
parsing annual reports, detecting candlestick patterns, and synthesizing investment insights 
through a multi-agent architecture.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   AGENTIC INTERFACE                      │
│  ┌──────────────┐ ┌─────────────────┐ ┌──────────────┐ │
│  │    Chart      │ │  Fundamental    │ │     Lead     │ │
│  │  Technician   │ │   Analyst       │ │  Researcher  │ │
│  └──────┬───────┘ └───────┬─────────┘ └──────┬───────┘ │
│         │                 │                   │          │
│  ┌──────▼─────────────────▼───────────────────▼───────┐ │
│  │            ANALYTICAL ENGINE                        │ │
│  │  • Cross-Modal Correlation                          │ │
│  │  • Time-Series Vision Transformer                   │ │
│  │  • Technical & Fundamental Analysis                 │ │
│  └──────────────────┬─────────────────────────────────┘ │
│                     │                                    │
│  ┌──────────────────▼─────────────────────────────────┐ │
│  │              VISION MODULE                          │ │
│  │  • Chart Interpreter (Donut/LayoutLMv3)             │ │
│  │  • Candlestick Pattern Detector (YOLOv8)            │ │
│  │  • OCR Engine (TrOCR/EasyOCR)                       │ │
│  │  • Layout Parser (LayoutLMv3)                       │ │
│  │  • Visual Grounding (GradCAM heatmaps)              │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

## Datasets Used

| Dataset | Source | Purpose |
|---------|--------|---------|
| FINMME | HuggingFace | 11K+ multimodal financial reasoning samples |
| FinFact | HuggingFace | Financial claim fact-checking with visual evidence |
| ChartQA | HuggingFace | Chart question-answering training |
| Candlestick Patterns | Roboflow | Pattern detection in candlestick charts |
| Candle Stick Patterns | Kaggle | 35K+ pattern images for classification |
| SEC EDGAR | SEC.gov | Financial statement ground truth (XBRL) |
| NSE/BSE Filings | NSE India | Indian corporate filings & annual reports |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download datasets
python -m datasets.downloader --all

# Run the full pipeline on a company
python run_pipeline.py --company HDFC --mode full

# Run individual modules
python run_pipeline.py --company HDFC --mode vision-only
python run_pipeline.py --company HDFC --mode analysis-only
```

## Project Structure

```
ss/
├── config.py                  # Global configuration
├── run_pipeline.py            # Main entry point
├── requirements.txt           # Dependencies
├── data_modules/              # Dataset downloading & loading
├── vision/                    # Vision Module (Eyes)
├── analytics/                 # Analytical Engine (Brain)
├── agents/                    # Agentic Interface (Expert)
├── models/                    # Model definitions
├── training/                  # Training scripts
├── utils/                     # Utilities
└── data/                      # Data storage (ignored by git)
```
