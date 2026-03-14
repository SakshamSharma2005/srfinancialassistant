"""
Training Script for Time-Series Vision Transformer (TS-ViT).

Trains the temporal model on sequences of chart images to predict
future price direction and strength.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from analytics.time_series_vit import TimeSeriesVisionTransformer, ChartSequenceBuilder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalChartDataset(Dataset):
    """
    Creates chart sequences from OHLCV data with labels based on future returns.
    Labels: 0=Strong Sell, 1=Sell, 2=Hold, 3=Buy, 4=Strong Buy
    """

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_length: int = 20,
        window_size: int = 30,
        step_size: int = 5,
        forward_days: int = 5,
        img_size: int = 224,
    ):
        self.df = df
        self.sequence_length = sequence_length
        self.window_size = window_size
        self.step_size = step_size
        self.forward_days = forward_days
        self.builder = ChartSequenceBuilder(sequence_length, img_size)

        min_required = window_size + (sequence_length - 1) * step_size + forward_days
        self.valid_indices = list(range(min_required, len(df)))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        end_idx = self.valid_indices[idx]
        start_idx = end_idx - self.window_size - (self.sequence_length - 1) * self.step_size

        # Generate chart sequence
        sub_df = self.df.iloc[start_idx:end_idx]
        images = self.builder.build_from_ohlcv(sub_df, self.window_size, self.step_size)
        tensor = self.builder.images_to_tensor(images).squeeze(0)  # [T, C, H, W]

        # Compute label based on future returns
        current_price = self.df.iloc[end_idx - 1]["Close"]
        future_price = self.df.iloc[min(end_idx + self.forward_days - 1, len(self.df) - 1)]["Close"]
        ret = (future_price / current_price - 1) * 100

        if ret < -3:
            label = 0  # Strong Sell
        elif ret < -1:
            label = 1  # Sell
        elif ret < 1:
            label = 2  # Hold
        elif ret < 3:
            label = 3  # Buy
        else:
            label = 4  # Strong Buy

        return tensor, label, ret


def train(args):
    device = config.DEVICE

    # Load OHLCV data from multiple tickers
    logger.info("Loading market data...")
    from analytics.technical_analyzer import TechnicalAnalyzer

    analyzer = TechnicalAnalyzer()
    tickers = [t.strip() for t in args.ticker.split(",")]
    all_dfs = []

    for ticker in tickers:
        try:
            df = analyzer.fetch_market_data(ticker, period=args.period)
            if not df.empty and len(df) > 100:
                # Flatten MultiIndex columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                all_dfs.append(df)
                logger.info(f"  {ticker}: {len(df)} rows")
        except Exception as e:
            logger.warning(f"  {ticker}: failed ({e})")

    if not all_dfs:
        logger.error("No data available from any ticker.")
        return

    logger.info(f"Loaded data from {len(all_dfs)} tickers")

    # Create datasets from each ticker
    datasets = []
    for df in all_dfs:
        ds = TemporalChartDataset(
            df, sequence_length=args.seq_length,
            window_size=30, step_size=5,
            forward_days=args.forward_days,
        )
        if len(ds) >= 5:
            datasets.append(ds)

    if not datasets:
        logger.error("Insufficient data from all tickers")
        return

    combined_dataset = torch.utils.data.ConcatDataset(datasets)
    logger.info(f"Total samples: {len(combined_dataset)}")

    # Split
    train_size = int(0.8 * len(combined_dataset))
    val_size = len(combined_dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(combined_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Model
    model = TimeSeriesVisionTransformer(
        sequence_length=args.seq_length,
        num_classes=5,
    )
    model.to(device)

    # Only train temporal parameters (spatial encoder is frozen via torch.no_grad in encode_frame)
    temporal_params = []
    for name, param in model.named_parameters():
        if 'spatial_encoder' not in name:
            temporal_params.append(param)
        else:
            param.requires_grad = False

    trainable_count = sum(p.numel() for p in temporal_params)
    total_count = sum(p.numel() for p in model.parameters())
    logger.info(f"Training {trainable_count:,} / {total_count:,} params ({trainable_count/total_count*100:.1f}%)")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(temporal_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    save_dir = config.MODEL_DIR / "ts_vit"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for frames, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            frames = frames.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            cls_logits, trend = model(frames)
            loss = criterion(cls_logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * frames.size(0)
            correct += (cls_logits.argmax(dim=-1) == labels).sum().item()
            total += frames.size(0)

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for frames, labels, _ in val_loader:
                frames = frames.to(device)
                labels = labels.to(device)
                cls_logits, _ = model(frames)
                val_correct += (cls_logits.argmax(dim=-1) == labels).sum().item()
                val_total += frames.size(0)

        train_acc = correct / max(total, 1)
        val_acc = val_correct / max(val_total, 1)

        logger.info(
            f"Epoch {epoch+1}/{args.epochs} — "
            f"Loss: {train_loss/max(total,1):.4f}, "
            f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_dir / "best_model.pth")
            logger.info(f"  → Best model saved (Val Acc: {val_acc:.4f})")

    logger.info(f"TS-ViT training complete. Best Val Acc: {best_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, default="AAPL")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seq_length", type=int, default=10)
    parser.add_argument("--forward_days", type=int, default=5)
    train(parser.parse_args())
