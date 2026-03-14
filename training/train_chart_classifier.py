"""
Training Script for Chart Type Classifier.

Trains the chart type classifier on ChartQA and custom chart datasets
to distinguish between: Line, Bar, Candlestick, Pie, Scatter, Area, etc.
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from vision.chart_interpreter import ChartTypeClassifier
from utils.metrics import classification_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_transforms(img_size: int):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform


def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(loader, desc="Training", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=-1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Validating", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        all_preds.extend(outputs.argmax(dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_preds)
    metrics = classification_metrics(
        np.array(all_labels), np.array(all_preds), labels=config.CHART_TYPES,
    )

    return avg_loss, metrics


def train(args):
    device = config.DEVICE
    img_size = config.MODELS["chart_classifier"]["img_size"]
    train_transform, val_transform = get_transforms(img_size)

    # Load dataset
    logger.info("Loading chart classification dataset...")
    from data_modules.loaders import CandlestickPatternDataset

    dataset = CandlestickPatternDataset(transform=train_transform)
    if len(dataset) == 0:
        logger.error("No data found. Run datasets/downloader.py first.")
        return

    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=config.TRAINING["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=config.TRAINING["num_workers"], pin_memory=True,
    )

    # Model
    num_classes = len(dataset.dataset.label_to_idx) if hasattr(dataset, "dataset") else 10
    model = ChartTypeClassifier(num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.TRAINING["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler("cuda") if config.TRAINING["mixed_precision"] and device.type == "cuda" else None

    # Training loop
    best_f1 = 0
    patience_counter = 0
    save_dir = config.MODEL_DIR / "chart_classifier"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        f1 = val_metrics["f1_macro"]
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} — "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, F1: {f1:.4f}, Acc: {val_metrics['accuracy']:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), save_dir / "best_model.pth")
            logger.info(f"  → New best model saved (F1: {f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.TRAINING["early_stopping_patience"]:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    logger.info(f"Training complete. Best F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.TRAINING["epochs"])
    parser.add_argument("--batch_size", type=int, default=config.TRAINING["batch_size"])
    parser.add_argument("--lr", type=float, default=config.TRAINING["learning_rate"])
    train(parser.parse_args())
