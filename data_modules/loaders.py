"""
Dataset Loaders — Unified interface for loading all financial datasets.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


def _hf_load_from_disk(path: str):
    """Load a HuggingFace dataset from disk."""
    from datasets import load_from_disk
    return load_from_disk(path)


# ─── FINMME Dataset ─────────────────────────────────────────────

class FinMMEDataset(Dataset):
    """FINMME: 11K+ multimodal financial reasoning samples."""

    def __init__(self, split: str = "train", transform=None):
        self.transform = transform
        self.data_dir = config.DATASETS["finmme"]["local_dir"] / "dataset"

        try:
            ds = _hf_load_from_disk(str(self.data_dir))
            self.dataset = ds[split] if split in ds else ds
        except Exception:
            logger.warning("FINMME dataset not found on disk. Run downloader first.")
            self.dataset = None

    def __len__(self):
        return len(self.dataset) if self.dataset else 0

    def __getitem__(self, idx):
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded")

        item = self.dataset[idx]
        result = {"text": item.get("question", item.get("text", "")), "label": item.get("answer", item.get("label", ""))}

        if "image" in item and item["image"] is not None:
            img = item["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(img).convert("RGB")
            if self.transform:
                img = self.transform(img)
            result["image"] = img

        return result


# ─── ChartQA Dataset ────────────────────────────────────────────

class ChartQADataset(Dataset):
    """ChartQA: Chart question-answering dataset."""

    def __init__(self, split: str = "train", transform=None):
        self.transform = transform
        self.data_dir = config.DATASETS["chartqa"]["local_dir"] / "dataset"

        try:
            ds = _hf_load_from_disk(str(self.data_dir))
            self.dataset = ds[split] if split in ds else ds
        except Exception:
            logger.warning("ChartQA dataset not found on disk. Run downloader first.")
            self.dataset = None

    def __len__(self):
        return len(self.dataset) if self.dataset else 0

    def __getitem__(self, idx):
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded")

        item = self.dataset[idx]
        result = {
            "question": item.get("question", ""),
            "answer": item.get("answer", ""),
        }

        if "image" in item and item["image"] is not None:
            img = item["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(img).convert("RGB")
            if self.transform:
                img = self.transform(img)
            result["image"] = img

        return result


# ─── Candlestick Pattern Dataset ────────────────────────────────

class CandlestickPatternDataset(Dataset):
    """Candlestick pattern image dataset for classification/detection."""

    PATTERN_LABELS = config.MODELS["candlestick_detector"]["patterns"]

    def __init__(self, data_dir: Path = None, transform=None, mode: str = "classification"):
        self.transform = transform
        self.mode = mode

        if data_dir is None:
            data_dir = config.DATASETS["candlestick_kaggle"]["local_dir"]

        self.data_dir = Path(data_dir)
        self.samples = []
        self.labels = []
        self._load_samples()

    def _load_samples(self):
        """Scan directory for pattern images organized by folder name = label."""
        if not self.data_dir.exists():
            logger.warning(f"Candlestick data directory not found: {self.data_dir}")
            return

        for label_dir in sorted(self.data_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label_name = label_dir.name
            for img_path in label_dir.glob("*.png"):
                self.samples.append(img_path)
                self.labels.append(label_name)
            for img_path in label_dir.glob("*.jpg"):
                self.samples.append(img_path)
                self.labels.append(label_name)

        # Build label mapping
        unique_labels = sorted(set(self.labels))
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        logger.info(f"Loaded {len(self.samples)} candlestick images with {len(unique_labels)} pattern types")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        label_idx = self.label_to_idx[label]

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return {"image": img, "label": label_idx, "label_name": label, "path": str(img_path)}


# ─── YOLO Detection Dataset (Roboflow format) ───────────────────

class CandlestickDetectionDataset(Dataset):
    """YOLO-format candlestick pattern detection dataset from Roboflow."""

    def __init__(self, data_dir: Path = None, split: str = "train", transform=None):
        self.transform = transform

        if data_dir is None:
            data_dir = config.DATASETS["candlestick_roboflow"]["local_dir"]

        self.data_dir = Path(data_dir) / split
        self.img_dir = self.data_dir / "images"
        self.lbl_dir = self.data_dir / "labels"
        self.samples = []

        if self.img_dir.exists():
            self.samples = sorted(self.img_dir.glob("*.jpg")) + sorted(self.img_dir.glob("*.png"))
            logger.info(f"Loaded {len(self.samples)} detection images from {self.img_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label_path = self.lbl_dir / (img_path.stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        # Parse YOLO labels: class_id cx cy w h
        boxes = []
        class_ids = []
        if label_path.exists():
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_ids.append(int(parts[0]))
                        boxes.append([float(x) for x in parts[1:5]])

        return {
            "image": img,
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "class_ids": torch.tensor(class_ids, dtype=torch.long) if class_ids else torch.zeros(0, dtype=torch.long),
        }


# ─── SEC EDGAR Financial Statements ─────────────────────────────

class SECEdgarDataset:
    """SEC EDGAR flattened XBRL financial statement data."""

    def __init__(self, data_dir: Path = None):
        if data_dir is None:
            data_dir = config.DATASETS["sec_edgar"]["local_dir"]
        self.data_dir = Path(data_dir)

    def load_submissions(self, quarter_dir: str) -> Optional[pd.DataFrame]:
        """Load company submission data for a quarter (e.g., '2023q4')."""
        sub_path = self.data_dir / quarter_dir / "sub.txt"
        if sub_path.exists():
            return pd.read_csv(sub_path, sep="\t", low_memory=False)
        return None

    def load_numbers(self, quarter_dir: str) -> Optional[pd.DataFrame]:
        """Load numeric financial data for a quarter."""
        num_path = self.data_dir / quarter_dir / "num.txt"
        if num_path.exists():
            return pd.read_csv(num_path, sep="\t", low_memory=False)
        return None

    def load_tags(self, quarter_dir: str) -> Optional[pd.DataFrame]:
        """Load XBRL tag definitions."""
        tag_path = self.data_dir / quarter_dir / "tag.txt"
        if tag_path.exists():
            return pd.read_csv(tag_path, sep="\t", low_memory=False)
        return None

    def get_company_financials(self, ticker: str, quarter_dir: str) -> Optional[pd.DataFrame]:
        """Get financial data for a specific company."""
        subs = self.load_submissions(quarter_dir)
        nums = self.load_numbers(quarter_dir)
        if subs is None or nums is None:
            return None

        # Find company by ticker
        company = subs[subs["instance"].str.contains(ticker, case=False, na=False)]
        if company.empty:
            return None

        adsh_list = company["adsh"].tolist()
        return nums[nums["adsh"].isin(adsh_list)]


# ─── Synthetic Financial Data ────────────────────────────────────

class SyntheticFinancialDataset(Dataset):
    """Loads synthetic financial data for development/testing."""

    def __init__(self, data_type: str = "ohlcv"):
        synth_dir = config.PROCESSED_DATA_DIR / "synthetic"
        if data_type == "ohlcv":
            csv_path = synth_dir / "synthetic_ohlcv.csv"
            if csv_path.exists():
                self.data = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            else:
                self.data = pd.DataFrame()
        elif data_type == "fundamentals":
            csv_path = synth_dir / "synthetic_fundamentals.csv"
            if csv_path.exists():
                self.data = pd.read_csv(csv_path)
            else:
                self.data = pd.DataFrame()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data.iloc[idx].to_dict()

    def to_dataframe(self) -> pd.DataFrame:
        return self.data


# ─── FinFact Dataset ─────────────────────────────────────────────

class FinFactDataset(Dataset):
    """FinFact: Financial claim fact-checking with evidence."""

    def __init__(self, split: str = "train"):
        self.data_dir = config.DATASETS["finfact"]["local_dir"] / "dataset"
        try:
            ds = _hf_load_from_disk(str(self.data_dir))
            self.dataset = ds[split] if split in ds else ds
        except Exception:
            logger.warning("FinFact dataset not found. Run downloader first.")
            self.dataset = None

    def __len__(self):
        return len(self.dataset) if self.dataset else 0

    def __getitem__(self, idx):
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded")
        item = self.dataset[idx]
        return {
            "query": item.get("query", ""),
            "positive": item.get("positive", ""),
            "negative": item.get("negative", ""),
        }


# ─── Unified DataLoader Factory ─────────────────────────────────

def get_dataloader(
    dataset_name: str,
    split: str = "train",
    batch_size: int = None,
    transform=None,
    **kwargs,
) -> DataLoader:
    """Factory function to create dataloaders for any dataset."""
    if batch_size is None:
        batch_size = config.TRAINING["batch_size"]

    dataset_map = {
        "finmme": lambda: FinMMEDataset(split=split, transform=transform),
        "chartqa": lambda: ChartQADataset(split=split, transform=transform),
        "finfact": lambda: FinFactDataset(split=split),
        "candlestick": lambda: CandlestickPatternDataset(transform=transform),
        "candlestick_detection": lambda: CandlestickDetectionDataset(split=split, transform=transform),
    }

    if dataset_name not in dataset_map:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(dataset_map.keys())}")

    dataset = dataset_map[dataset_name]()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=config.TRAINING["num_workers"],
        pin_memory=True,
        **kwargs,
    )
