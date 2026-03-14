"""
Vision-Agent Global Configuration
"""
import os
from pathlib import Path

# ─── Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
MODEL_DIR = DATA_DIR / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Create directories
for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CACHE_DIR, MODEL_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Dataset Sources ────────────────────────────────────────────
DATASETS = {
    "finmme": {
        "source": "huggingface",
        "repo_id": "luojunyu/FinMME",
        "description": "11K+ multimodal financial reasoning samples across 18 domains",
        "local_dir": RAW_DATA_DIR / "finmme",
    },
    "finfact": {
        "source": "huggingface",
        "repo_id": "FinanceMTEB/FinFact-reranking",
        "description": "3,300+ claims annotated with visual and textual evidence",
        "local_dir": RAW_DATA_DIR / "finfact",
    },
    "chartqa": {
        "source": "huggingface",
        "repo_id": "HuggingFaceM4/ChartQA",
        "description": "Chart question-answering dataset",
        "local_dir": RAW_DATA_DIR / "chartqa",
    },
    "candlestick_roboflow": {
        "source": "roboflow",
        "urls": [
            "https://universe.roboflow.com/space307/chart-ct0xd/dataset/41",
            "https://universe.roboflow.com/candlestickpatterndataset/candle-stick-pattern-detection",
        ],
        "description": "Annotated candlestick chart pattern images from Roboflow",
        "local_dir": RAW_DATA_DIR / "candlestick_roboflow",
    },
    "candlestick_kaggle": {
        "source": "kaggle",
        "dataset_id": "mineshjethva/candle-stick-patterns",
        "description": "35K+ candlestick pattern images covering 500+ unique patterns",
        "local_dir": RAW_DATA_DIR / "candlestick_kaggle",
    },
    "sec_edgar": {
        "source": "sec",
        "base_url": "https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets",
        "description": "Flattened XBRL financial statement data",
        "local_dir": RAW_DATA_DIR / "sec_edgar",
    },
}

# ─── Model Configuration ────────────────────────────────────────
MODELS = {
    "chart_classifier": {
        "backbone": "resnet50",
        "num_classes": 10,  # Line, Bar, Candlestick, Pie, Scatter, Area, Waterfall, Heatmap, Box, Radar
        "img_size": 384,
    },
    "candlestick_detector": {
        "model": "yolov8m",
        "img_size": 640,
        "patterns": [
            "Doji", "Hammer", "Inverted_Hammer", "Bullish_Engulfing",
            "Bearish_Engulfing", "Morning_Star", "Evening_Star",
            "Three_White_Soldiers", "Three_Black_Crows", "Shooting_Star",
            "Hanging_Man", "Piercing_Line", "Dark_Cloud_Cover",
            "Spinning_Top", "Marubozu", "Harami", "Tweezer_Top",
            "Tweezer_Bottom", "Head_Shoulders", "Double_Top", "Double_Bottom",
        ],
    },
    "chart_understanding": {
        "model": "naver-clova-ix/donut-base",
        "max_length": 512,
        "img_size": (720, 960),
    },
    "ocr_engine": {
        "model": "microsoft/trocr-base-printed",
        "languages": ["en"],
    },
    "layout_parser": {
        "model": "microsoft/layoutlmv3-base",
        "max_seq_length": 512,
    },
    "ts_vision_transformer": {
        "model": "google/vit-base-patch16-224",
        "sequence_length": 20,  # Number of temporal frames/charts
        "hidden_dim": 768,
        "num_heads": 12,
        "num_layers": 6,
    },
}

# ─── Candlestick Super-Classes (merged for better accuracy) ──────
CANDLESTICK_MERGED = {
    "Bullish": [
        "Hammer", "Inverted_Hammer", "Bullish_Engulfing",
        "Morning_Star", "Piercing_Line", "Three_White_Soldiers",
    ],
    "Bearish": [
        "Hanging_Man", "Shooting_Star", "Bearish_Engulfing",
        "Evening_Star", "Dark_Cloud_Cover", "Three_Black_Crows",
    ],
    "Neutral": ["Doji", "Spinning_Top"],
    "Reversal": [
        "Harami", "Head_Shoulders", "Double_Top",
        "Double_Bottom", "Tweezer_Top", "Tweezer_Bottom",
    ],
    "Continuation": ["Marubozu"],
}
CANDLESTICK_MERGED_CLASSES = list(CANDLESTICK_MERGED.keys())

# ─── Chart Types ─────────────────────────────────────────────────
CHART_TYPES = [
    "line_chart", "bar_chart", "candlestick_chart", "pie_chart",
    "scatter_plot", "area_chart", "waterfall_chart", "heatmap",
    "box_plot", "radar_chart",
]

# ─── Financial Metrics ──────────────────────────────────────────
FUNDAMENTAL_METRICS = [
    "Revenue", "EBITDA", "Net_Income", "EPS", "PE_Ratio",
    "PB_Ratio", "ROE", "ROA", "Debt_to_Equity", "Current_Ratio",
    "Operating_Margin", "Net_Margin", "Free_Cash_Flow",
    "Dividend_Yield", "Market_Cap",
]

TECHNICAL_INDICATORS = [
    "SMA_20", "SMA_50", "SMA_200", "EMA_12", "EMA_26",
    "RSI_14", "MACD", "MACD_Signal", "Bollinger_Upper",
    "Bollinger_Lower", "ATR_14", "OBV", "VWAP",
    "Stochastic_K", "Stochastic_D", "ADX",
]

# ─── Agent Configuration ────────────────────────────────────────
AGENT_CONFIG = {
    "chart_technician": {
        "role": "Chart Technician",
        "description": "Analyzes price charts, identifies patterns, and provides technical signals",
        "tools": ["chart_interpreter", "candlestick_detector", "technical_analyzer"],
    },
    "fundamental_analyst": {
        "role": "Fundamental Analyst",
        "description": "Analyzes financial statements, calculates ratios, and evaluates company health",
        "tools": ["ocr_engine", "layout_parser", "fundamental_analyzer"],
    },
    "lead_researcher": {
        "role": "Lead Researcher",
        "description": "Synthesizes technical and fundamental analysis into investment recommendations",
        "tools": ["correlation_engine", "ts_vision_transformer", "visual_grounding"],
    },
}

# ─── Training Configuration ─────────────────────────────────────
TRAINING = {
    "batch_size": 16,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "epochs": 50,
    "warmup_steps": 500,
    "grad_accum_steps": 4,
    "mixed_precision": True,
    "seed": 42,
    "num_workers": 4,
    "early_stopping_patience": 10,
}

# ─── Device ──────────────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()
