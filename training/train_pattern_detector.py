"""
Training Script for Candlestick Pattern Detector (YOLOv8).

Fine-tunes YOLOv8 on Roboflow + Kaggle candlestick pattern datasets.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_yolo_detector(args):
    """Fine-tune YOLOv8 for candlestick pattern detection."""
    from ultralytics import YOLO

    logger.info("Loading YOLOv8 model for fine-tuning...")
    model = YOLO("yolov8m.pt")

    # Prepare data YAML for Roboflow-format dataset
    data_yaml = args.data_yaml
    if not data_yaml:
        # Check if Roboflow data exists
        roboflow_dir = config.DATASETS["candlestick_roboflow"]["local_dir"]
        data_yaml_path = roboflow_dir / "data.yaml"

        if not data_yaml_path.exists():
            logger.info("Creating data.yaml for candlestick detection...")
            patterns = config.MODELS["candlestick_detector"]["patterns"]

            yaml_content = f"""
train: {roboflow_dir}/train/images
val: {roboflow_dir}/valid/images
test: {roboflow_dir}/test/images

nc: {len(patterns)}
names: {patterns}
"""
            data_yaml_path.write_text(yaml_content)
            logger.info(f"Created {data_yaml_path}")
            logger.info("NOTE: Ensure Roboflow dataset is downloaded to the expected directories")

        data_yaml = str(data_yaml_path)

    # Training
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=config.MODELS["candlestick_detector"]["img_size"],
        batch=args.batch_size,
        device="0" if config.DEVICE.type == "cuda" else "cpu",
        project=str(config.OUTPUT_DIR / "yolo_training"),
        name="candlestick_detector",
        patience=20,
        save=True,
        plots=True,
        verbose=True,
    )

    logger.info("YOLOv8 training complete!")
    return results


def train_pattern_classifier(args):
    """Train candlestick pattern classifier on Kaggle dataset."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import transforms
    from tqdm import tqdm

    from vision.candlestick_detector import CandlestickPatternClassifier
    from data_modules.loaders import CandlestickPatternDataset

    device = config.DEVICE

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = CandlestickPatternDataset(
        data_dir=config.DATASETS["candlestick_kaggle"]["local_dir"],
        transform=transform,
    )

    if len(dataset) == 0:
        logger.error("No candlestick pattern data found. Download from Kaggle first.")
        return

    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    num_classes = len(dataset.label_to_idx)
    model = CandlestickPatternClassifier(num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0
    save_dir = config.MODEL_DIR / "candlestick_classifier"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(dim=-1) == labels).sum().item()
                val_total += images.size(0)

        train_acc = correct / total
        val_acc = val_correct / val_total

        logger.info(f"Epoch {epoch+1} — Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_dir / "best_model.pth")
            logger.info(f"  → Best model saved (Val Acc: {val_acc:.4f})")

    logger.info(f"Training complete. Best Val Acc: {best_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["detector", "classifier"], default="classifier")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data_yaml", type=str, default=None, help="Path to YOLO data.yaml")

    args = parser.parse_args()

    if args.mode == "detector":
        train_yolo_detector(args)
    else:
        train_pattern_classifier(args)
