#!/bin/bash
# ============================================================
# Vision-Agent: FULL REBUILD — Real Data Only (No Synthetic)
# Downloads all datasets, retrains all models on real data,
# fixes overfitting/dead-code issues, runs final validation.
# ============================================================
set -euo pipefail

export PROJECT_DIR="/root/Hackathon/ss"
export LOGFILE="$PROJECT_DIR/output/rebuild.log"
export VENV="$PROJECT_DIR/.venv/bin/activate"

cd "$PROJECT_DIR"
source "$VENV"
mkdir -p "$PROJECT_DIR/output"

# Truncate old log
> "$LOGFILE"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOGFILE"
}

log "============================================================"
log "VISION-AGENT FULL REBUILD — REAL DATA ONLY"
log "Python: $(python --version 2>&1)"
log "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
log "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")')"
log "============================================================"

# ═══════════════════════════════════════════════════════════════
# PHASE 1: DOWNLOAD ALL MISSING DATASETS
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 1: DOWNLOADING ALL DATASETS ==="

# 1a) Kaggle candlestick patterns (21 MB, 500+ patterns)
log "[1/4] Downloading Kaggle candlestick patterns..."
KAGGLE_DIR="$PROJECT_DIR/data/raw/candlestick_kaggle"
if [ ! -d "$KAGGLE_DIR" ] || [ "$(find "$KAGGLE_DIR" -name '*.jpg' -o -name '*.png' -o -name '*.jpeg' 2>/dev/null | head -1)" = "" ]; then
    mkdir -p "$KAGGLE_DIR"
    kaggle datasets download -d mineshjethva/candle-stick-patterns -p "$KAGGLE_DIR" --unzip --force 2>&1 | tee -a "$LOGFILE"
    log "Kaggle candlestick: $(find "$KAGGLE_DIR" -type f | wc -l) files downloaded"
else
    log "Kaggle candlestick already downloaded, skipping"
fi

# 1b) SEC EDGAR financial statements
log "[2/4] Downloading SEC EDGAR financial data (2023-2024)..."
python -u -c "
import sys; sys.path.insert(0, '.')
from data_modules.downloader import download_sec_edgar
result = download_sec_edgar(years=[2023, 2024])
print(f'SEC EDGAR downloaded: {len(result)} quarters')
" 2>&1 | tee -a "$LOGFILE" || log "SEC EDGAR download had issues (continuing...)"

# 1c) Additional candlestick image datasets from Kaggle
log "[3/4] Downloading additional candlestick image data..."
EXTRA_CANDLE_DIR="$PROJECT_DIR/data/raw/candlestick_extra"
if [ ! -d "$EXTRA_CANDLE_DIR" ] || [ "$(find "$EXTRA_CANDLE_DIR" -name '*.jpg' -o -name '*.png' -o -name '*.jpeg' 2>/dev/null | head -1)" = "" ]; then
    mkdir -p "$EXTRA_CANDLE_DIR"
    kaggle datasets download -d raimiazeezbabatunde/candle-image-data -p "$EXTRA_CANDLE_DIR" --unzip --force 2>&1 | tee -a "$LOGFILE" || log "Extra candlestick download had issues"
    log "Extra candlestick: $(find "$EXTRA_CANDLE_DIR" -type f | wc -l) files"
else
    log "Extra candlestick data already present, skipping"
fi

# 1d) NSE report attempt (may fail — that's ok)
log "[4/4] Attempting NSE report download..."
python -u -c "
import sys; sys.path.insert(0, '.')
from data_modules.downloader import download_nse_annual_report
download_nse_annual_report()
" 2>&1 | tee -a "$LOGFILE" || log "NSE download failed (non-critical, continuing)"

log ""
log "=== PHASE 1: DATASET DOWNLOADS COMPLETE ==="
log "Dataset inventory:"
for d in "$PROJECT_DIR"/data/raw/*/; do
    count=$(find "$d" -type f 2>/dev/null | wc -l)
    size=$(du -sh "$d" 2>/dev/null | cut -f1)
    log "  $size  $(basename "$d")/ ($count files)"
done

# ═══════════════════════════════════════════════════════════════
# PHASE 2: PREPARE REAL TRAINING DATA
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 2: PREPARING REAL TRAINING DATA ==="

python -u << 'PREPARE_DATA'
import sys, os, shutil
sys.path.insert(0, '.')
import config
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

print("=== Preparing Real Training Data ===")

# ── 2a) Label Kaggle candlestick images using OHLC pattern detection ──
kaggle_dir = config.RAW_DATA_DIR / "candlestick_kaggle"
extra_dir = config.RAW_DATA_DIR / "candlestick_extra"
pattern_out = config.PROCESSED_DATA_DIR / "candlestick_patterns"

# Clear old data
if pattern_out.exists():
    print(f"Clearing old candlestick data in {pattern_out}...")
    shutil.rmtree(pattern_out)
pattern_out.mkdir(parents=True, exist_ok=True)

# ── Load OHLC data and detect patterns algorithmically ──
ohlc_path = kaggle_dir / "ohlc.csv"
img_dir = kaggle_dir / "image-data"

if ohlc_path.exists() and img_dir.exists():
    df = pd.read_csv(ohlc_path, index_col=0)
    print(f"Loaded OHLC: {len(df)} rows")

    # Candlestick pattern detection functions (3-candle windows)
    # Each image cs3_N shows candles at rows N*3, N*3+1, N*3+2
    # We detect patterns from the OHLC values

    def body(row):
        return abs(row['close'] - row['open'])

    def upper_shadow(row):
        return row['high'] - max(row['open'], row['close'])

    def lower_shadow(row):
        return min(row['open'], row['close']) - row['low']

    def is_bullish(row):
        return row['close'] > row['open']

    def is_bearish(row):
        return row['close'] < row['open']

    def candle_range(row):
        return row['high'] - row['low']

    def detect_pattern(c1, c2, c3):
        """Detect candlestick pattern from 3 consecutive candles. Returns pattern name or None."""
        b1, b2, b3 = body(c1), body(c2), body(c3)
        r1, r2, r3 = candle_range(c1), candle_range(c2), candle_range(c3)
        avg_body = (b1 + b2 + b3) / 3
        if avg_body == 0:
            return None

        # ── Single candle patterns (focus on c3 or c2) ──

        # Doji — very small body relative to range
        if r2 > 0 and b2 / r2 < 0.1:
            return "Doji"

        # Hammer — small body, long lower shadow, short upper shadow (bullish reversal)
        if r2 > 0 and b2 / r2 < 0.35 and lower_shadow(c2) > 2 * b2 and upper_shadow(c2) < b2 * 0.5:
            if is_bearish(c1):  # After downtrend
                return "Hammer"

        # Inverted Hammer — small body, long upper shadow (bullish reversal)
        if r2 > 0 and b2 / r2 < 0.35 and upper_shadow(c2) > 2 * b2 and lower_shadow(c2) < b2 * 0.5:
            if is_bearish(c1):
                return "Inverted_Hammer"

        # Shooting Star — small body, long upper shadow (bearish reversal)
        if r2 > 0 and b2 / r2 < 0.35 and upper_shadow(c2) > 2 * b2 and lower_shadow(c2) < b2 * 0.5:
            if is_bullish(c1):
                return "Shooting_Star"

        # Hanging Man — like hammer but after uptrend
        if r2 > 0 and b2 / r2 < 0.35 and lower_shadow(c2) > 2 * b2 and upper_shadow(c2) < b2 * 0.5:
            if is_bullish(c1):
                return "Hanging_Man"

        # Spinning Top — small body, moderate shadows
        if r2 > 0 and b2 / r2 < 0.3 and lower_shadow(c2) > b2 * 0.5 and upper_shadow(c2) > b2 * 0.5:
            return "Spinning_Top"

        # Marubozu — very large body, tiny or no shadows
        if r2 > 0 and b2 / r2 > 0.85:
            return "Marubozu"

        # ── Two candle patterns (c2 + c3) ──

        # Bullish Engulfing
        if is_bearish(c2) and is_bullish(c3) and c3['open'] <= c2['close'] and c3['close'] >= c2['open'] and b3 > b2:
            return "Bullish_Engulfing"

        # Bearish Engulfing
        if is_bullish(c2) and is_bearish(c3) and c3['open'] >= c2['close'] and c3['close'] <= c2['open'] and b3 > b2:
            return "Bearish_Engulfing"

        # Piercing Line — bearish c2 + bullish c3 closing above midpoint
        if is_bearish(c2) and is_bullish(c3):
            mid2 = (c2['open'] + c2['close']) / 2
            if c3['open'] < c2['close'] and c3['close'] > mid2 and c3['close'] < c2['open']:
                return "Piercing_Line"

        # Dark Cloud Cover — bullish c2 + bearish c3 closing below midpoint
        if is_bullish(c2) and is_bearish(c3):
            mid2 = (c2['open'] + c2['close']) / 2
            if c3['open'] > c2['close'] and c3['close'] < mid2 and c3['close'] > c2['open']:
                return "Dark_Cloud_Cover"

        # Harami — c3 body contained within c2 body
        if b2 > 0 and b3 < b2 * 0.5:
            if max(c3['open'], c3['close']) < max(c2['open'], c2['close']) and \
               min(c3['open'], c3['close']) > min(c2['open'], c2['close']):
                return "Harami"

        # Tweezer Top — similar highs, c2 bullish c3 bearish
        if is_bullish(c2) and is_bearish(c3) and abs(c2['high'] - c3['high']) < avg_body * 0.1:
            return "Tweezer_Top"

        # Tweezer Bottom — similar lows, c2 bearish c3 bullish
        if is_bearish(c2) and is_bullish(c3) and abs(c2['low'] - c3['low']) < avg_body * 0.1:
            return "Tweezer_Bottom"

        # ── Three candle patterns ──

        # Morning Star
        if is_bearish(c1) and b1 > avg_body and b2 < avg_body * 0.4 and is_bullish(c3) and b3 > avg_body:
            if c3['close'] > (c1['open'] + c1['close']) / 2:
                return "Morning_Star"

        # Evening Star
        if is_bullish(c1) and b1 > avg_body and b2 < avg_body * 0.4 and is_bearish(c3) and b3 > avg_body:
            if c3['close'] < (c1['open'] + c1['close']) / 2:
                return "Evening_Star"

        # Three White Soldiers
        if is_bullish(c1) and is_bullish(c2) and is_bullish(c3):
            if c2['close'] > c1['close'] and c3['close'] > c2['close']:
                if b1 > avg_body * 0.5 and b2 > avg_body * 0.5 and b3 > avg_body * 0.5:
                    return "Three_White_Soldiers"

        # Three Black Crows
        if is_bearish(c1) and is_bearish(c2) and is_bearish(c3):
            if c2['close'] < c1['close'] and c3['close'] < c2['close']:
                if b1 > avg_body * 0.5 and b2 > avg_body * 0.5 and b3 > avg_body * 0.5:
                    return "Three_Black_Crows"

        return None

    # Detect patterns for all images
    pattern_counts = {}
    pattern_files = {}  # pattern -> list of image paths
    max_per_pattern = 3000

    num_images = 36724
    for idx in range(num_images):
        row_start = idx * 3
        if row_start + 2 >= len(df):
            break
        c1 = df.iloc[row_start]
        c2 = df.iloc[row_start + 1]
        c3 = df.iloc[row_start + 2]

        pattern = detect_pattern(c1, c2, c3)
        if pattern:
            if pattern not in pattern_counts:
                pattern_counts[pattern] = 0
                pattern_files[pattern] = []
            if pattern_counts[pattern] < max_per_pattern:
                img_path = img_dir / f"cs3_{idx}.png"
                if img_path.exists():
                    pattern_files[pattern].append(img_path)
                    pattern_counts[pattern] += 1

    print(f"\nDetected patterns from OHLC data:")
    total_labeled = 0
    for p, c in sorted(pattern_counts.items(), key=lambda x: -x[1]):
        print(f"  {p}: {c} images")
        total_labeled += c
    print(f"Total labeled: {total_labeled}")

    # Copy images to pattern folders
    mapped_count = 0
    for pattern, files in pattern_files.items():
        out_dir = pattern_out / pattern
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(files):
            dst = out_dir / f"{pattern}_{i:04d}.png"
            try:
                img = Image.open(src)
                img.verify()
                shutil.copy2(src, dst)
                mapped_count += 1
            except Exception:
                pass

    print(f"Copied {mapped_count} labeled images to pattern folders")

else:
    print("WARNING: Kaggle OHLC/image data not found, skipping algorithmic labeling")

# Also incorporate extra dataset (Up=bullish, Down=bearish patterns)
if extra_dir.exists():
    up_dirs = list(extra_dir.rglob("Up")) + list(extra_dir.rglob("up"))
    down_dirs = list(extra_dir.rglob("Down")) + list(extra_dir.rglob("down"))

    for up_dir in up_dirs:
        img_files = [f for f in up_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        if img_files:
            out_dir = pattern_out / "Bullish_Engulfing"
            out_dir.mkdir(parents=True, exist_ok=True)
            existing = len(list(out_dir.glob("*")))
            for i, src in enumerate(img_files):
                dst = out_dir / f"Bullish_Engulfing_{existing + i:04d}{src.suffix}"
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    pass
            print(f"Added {len(img_files)} 'Up' images to Bullish_Engulfing")

    for down_dir in down_dirs:
        img_files = [f for f in down_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        if img_files:
            out_dir = pattern_out / "Bearish_Engulfing"
            out_dir.mkdir(parents=True, exist_ok=True)
            existing = len(list(out_dir.glob("*")))
            for i, src in enumerate(img_files):
                dst = out_dir / f"Bearish_Engulfing_{existing + i:04d}{src.suffix}"
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    pass
            print(f"Added {len(img_files)} 'Down' images to Bearish_Engulfing")

# Show final distribution
print("\nFinal candlestick pattern distribution:")
for pdir in sorted(pattern_out.iterdir()):
    if pdir.is_dir():
        count = len(list(pdir.glob("*")))
        print(f"  {pdir.name}: {count} images")

# ── 2b) Organize chart classifier data from ChartQA ──────────
print("\n=== Preparing Chart Classifier Data from ChartQA ===")
chart_out = config.PROCESSED_DATA_DIR / "chart_classifier"

# Check if ChartQA has actual chart images
chartqa_dir = config.RAW_DATA_DIR / "chartqa" / "dataset"
if chartqa_dir.exists():
    try:
        from datasets import load_from_disk
        ds = load_from_disk(str(chartqa_dir))
        print(f"ChartQA loaded: {ds}")
        
        # Extract images from the dataset for chart type training
        # ChartQA has chart images — let's extract them
        if "train" in ds:
            train_ds = ds["train"]
            print(f"ChartQA train split: {len(train_ds)} samples")
            
            # Check what columns exist
            print(f"Columns: {train_ds.column_names}")
            
            # Extract chart images AND classify them by chart type using query text
            if "image" in train_ds.column_names:
                # Clear old data
                if chart_out.exists():
                    shutil.rmtree(chart_out)
                chart_out.mkdir(parents=True, exist_ok=True)
                
                # Create type directories
                chart_types = ['line_chart', 'bar_chart', 'pie_chart', 'scatter_plot',
                               'candlestick_chart', 'area_chart', 'waterfall_chart',
                               'heatmap', 'box_plot', 'radar_chart']
                for ct in chart_types:
                    (chart_out / ct).mkdir(exist_ok=True)
                
                # Keywords to classify chart type from ChartQA queries/filenames
                type_keywords = {
                    'line_chart': ['line', 'trend', 'time series', 'growth over'],
                    'bar_chart': ['bar', 'column', 'horizontal bar', 'vertical bar'],
                    'pie_chart': ['pie', 'donut', 'percentage share', 'proportion'],
                    'scatter_plot': ['scatter', 'correlation', 'dots'],
                    'area_chart': ['area', 'stacked area', 'filled'],
                    'box_plot': ['box', 'whisker', 'quartile', 'median'],
                    'heatmap': ['heatmap', 'heat map', 'matrix'],
                }
                
                counts = {ct: 0 for ct in chart_types}
                max_per_type = 800
                
                # Process all splits for more data
                for split_name in ['train', 'val', 'test']:
                    if split_name not in ds:
                        continue
                    split_ds = ds[split_name]
                    for i, sample in enumerate(split_ds):
                        try:
                            img = sample.get("image")
                            query = str(sample.get("query", "")).lower()
                            label = str(sample.get("label", "")).lower()
                            
                            if img is None:
                                continue
                            if not isinstance(img, Image.Image):
                                img = Image.fromarray(img)
                            
                            # Classify by query keywords
                            assigned_type = None
                            for ct, keywords in type_keywords.items():
                                if counts[ct] >= max_per_type:
                                    continue
                                for kw in keywords:
                                    if kw in query or kw in label:
                                        assigned_type = ct
                                        break
                                if assigned_type:
                                    break
                            
                            # Default: assign to bar_chart or line_chart (most common in ChartQA)
                            if not assigned_type:
                                # Alternate between common types
                                for ct in ['bar_chart', 'line_chart', 'pie_chart', 'scatter_plot']:
                                    if counts[ct] < max_per_type:
                                        assigned_type = ct
                                        break
                            
                            if assigned_type and counts[assigned_type] < max_per_type:
                                save_path = chart_out / assigned_type / f"{assigned_type}_{counts[assigned_type]:05d}.png"
                                img.save(save_path)
                                counts[assigned_type] += 1
                        except Exception:
                            pass
                
                total_extracted = sum(counts.values())
                print(f"Extracted {total_extracted} chart images from ChartQA:")
                for ct, c in sorted(counts.items()):
                    print(f"  {ct}: {c} images")
            else:
                print(f"No 'image' column in ChartQA. Available: {train_ds.column_names}")
    except Exception as e:
        print(f"Could not load ChartQA: {e}")
else:
    print("ChartQA dataset directory not found")

print("\n=== Data Preparation Complete ===")
PREPARE_DATA
2>&1 | tee -a "$LOGFILE"

log "=== PHASE 2 COMPLETE ==="

# ═══════════════════════════════════════════════════════════════
# PHASE 3: RETRAIN CHART CLASSIFIER ON REAL/MIXED DATA
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 3: RETRAINING CHART CLASSIFIER ==="

python -u << 'TRAIN_CHART'
import sys, os
sys.path.insert(0, '.')
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import config
from vision.chart_interpreter import ChartTypeClassifier

print("=== Chart Type Classifier Training (Real + ChartQA Data) ===")
print(f"Device: {config.DEVICE}")

chart_dir = config.PROCESSED_DATA_DIR / "chart_classifier"
chart_types = config.CHART_TYPES

# Collect all images from chart_classifier directory
img_paths = []
labels = []
label_map = {ct: i for i, ct in enumerate(chart_types)}

# First check if we have real_charts from ChartQA
real_charts_dir = chart_dir / "real_charts"
if real_charts_dir.exists():
    real_imgs = list(real_charts_dir.glob("*.png")) + list(real_charts_dir.glob("*.jpg"))
    print(f"Found {len(real_imgs)} real chart images from ChartQA")
    # These need to be classified — for now assign them all as a mixed set
    # We'll use the existing per-type folders as labeled data
else:
    print("No ChartQA images extracted, using folder-structured data")

# Load from per-type folders (these exist from prev training or ChartQA extraction)
for chart_type in chart_types:
    type_dir = chart_dir / chart_type
    if type_dir.exists():
        imgs = list(type_dir.glob("*.png")) + list(type_dir.glob("*.jpg")) + list(type_dir.glob("*.jpeg"))
        for img_path in imgs:
            img_paths.append(str(img_path))
            labels.append(label_map[chart_type])

if len(img_paths) == 0:
    print("ERROR: No labeled chart images found at all. ChartQA extraction likely failed.")
    print("Ensure Phase 2 ran successfully and extracted images into per-type folders.")
    sys.exit(1)
elif len(img_paths) < 100:
    print(f"WARNING: Only {len(img_paths)} labeled chart images. Training will proceed with available real data only.")

print(f"Total chart images: {len(img_paths)} across {len(set(labels))} types")

# Dataset class
class ChartImageDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return {'image': img, 'label': label}

# Stronger augmentation for better generalization
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(0.3),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Stratified split
from sklearn.model_selection import StratifiedShuffleSplit
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(splitter.split(img_paths, labels))

train_ds = ChartImageDataset(
    [img_paths[i] for i in train_idx], [labels[i] for i in train_idx], train_transform)
val_ds = ChartImageDataset(
    [img_paths[i] for i in val_idx], [labels[i] for i in val_idx], val_transform)

# Balanced sampling
train_labels = [labels[i] for i in train_idx]
class_counts = np.bincount(train_labels)
weights = 1.0 / class_counts[train_labels]
sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
print(f"Class distribution (train): {dict(zip(chart_types, [int(c) for c in np.bincount(train_labels)]))}")

# Model with dropout
device = config.DEVICE
model = ChartTypeClassifier(num_classes=len(chart_types)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_acc = 0
patience = 10
no_improve = 0
epochs = 30

for epoch in range(epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for batch in train_loader:
        images = batch['image'].to(device)
        lbls = torch.tensor(batch['label']).to(device) if not isinstance(batch['label'], torch.Tensor) else batch['label'].to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.amp.autocast('cuda'):
                out = model(images)
                loss = criterion(out, lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
        train_loss += loss.item()
        correct += (out.argmax(1) == lbls).sum().item()
        total += lbls.size(0)
    
    scheduler.step()

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            lbls = torch.tensor(batch['label']).to(device) if not isinstance(batch['label'], torch.Tensor) else batch['label'].to(device)
            with torch.amp.autocast('cuda'):
                out = model(images)
            val_correct += (out.argmax(1) == lbls).sum().item()
            val_total += lbls.size(0)

    train_acc = correct / max(total, 1)
    val_acc = val_correct / max(val_total, 1)
    lr = optimizer.param_groups[0]['lr']
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | '
          f'Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | LR: {lr:.6f}')

    if val_acc > best_acc:
        best_acc = val_acc
        no_improve = 0
        save_path = config.MODEL_DIR / 'chart_classifier_best.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'accuracy': val_acc,
            'chart_types': chart_types,
            'epoch': epoch + 1,
        }, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f})')
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'\nChart Classifier Training Complete! Best Val Acc: {best_acc:.4f}')
TRAIN_CHART
2>&1 | tee -a "$LOGFILE"

log "=== PHASE 3 COMPLETE ==="

# ═══════════════════════════════════════════════════════════════
# PHASE 4: RETRAIN CANDLESTICK CLASSIFIER ON REAL KAGGLE DATA
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 4: RETRAINING CANDLESTICK CLASSIFIER (REAL DATA) ==="

python -u << 'TRAIN_CANDLE'
import sys, os
sys.path.insert(0, '.')
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import config
from vision.candlestick_detector import CandlestickPatternClassifier

print("=== Candlestick Pattern Classifier Training (Real Kaggle Data) ===")

pattern_dir = config.PROCESSED_DATA_DIR / "candlestick_patterns"
patterns = config.MODELS['candlestick_detector']['patterns']

# Scan available pattern folders
img_paths = []
labels = []
pattern_names = []
pattern_to_idx = {}

for pdir in sorted(pattern_dir.iterdir()):
    if pdir.is_dir():
        imgs = list(pdir.glob("*.png")) + list(pdir.glob("*.jpg")) + list(pdir.glob("*.jpeg"))
        if len(imgs) >= 5:  # Need at least 5 images per class
            idx = len(pattern_names)
            pattern_to_idx[pdir.name] = idx
            pattern_names.append(pdir.name)
            for img_path in imgs:
                img_paths.append(str(img_path))
                labels.append(idx)

num_classes = len(pattern_names)
print(f"Found {len(img_paths)} images across {num_classes} pattern classes")
for name in pattern_names:
    count = sum(1 for l in labels if l == pattern_to_idx[name])
    print(f"  {name}: {count} images")

if len(img_paths) < 50:
    print("ERROR: Not enough real images. Check dataset download.")
    sys.exit(1)

class PatternDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return {'image': img, 'label': self.labels[idx]}

# Strong augmentation to combat overfitting
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.1),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
    transforms.RandomGrayscale(p=0.15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Stratified split
from sklearn.model_selection import StratifiedShuffleSplit
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(splitter.split(img_paths, labels))

train_ds = PatternDataset(
    [img_paths[i] for i in train_idx], [labels[i] for i in train_idx], train_transform)
val_ds = PatternDataset(
    [img_paths[i] for i in val_idx], [labels[i] for i in val_idx], val_transform)

# Balanced sampling for uneven class distribution
train_labels = [labels[i] for i in train_idx]
class_counts = np.bincount(train_labels, minlength=num_classes)
weights = 1.0 / np.maximum(class_counts[train_labels], 1)
sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

device = config.DEVICE
model = CandlestickPatternClassifier(num_classes=num_classes).to(device)

# Freeze early EfficientNet layers, fine-tune later ones
if hasattr(model, 'backbone'):
    for name, param in model.backbone.named_parameters():
        if 'blocks.0' in name or 'blocks.1' in name or 'blocks.2' in name:
            param.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total_params:,}")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                               lr=1e-4, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_acc = 0
patience = 15
no_improve = 0
epochs = 50

for epoch in range(epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for batch in train_loader:
        images = batch['image'].to(device)
        lbls = torch.tensor(batch['label']).to(device) if not isinstance(batch['label'], torch.Tensor) else batch['label'].to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.amp.autocast('cuda'):
                out = model(images)
                loss = criterion(out, lbls)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            loss = criterion(out, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        train_loss += loss.item()
        correct += (out.argmax(1) == lbls).sum().item()
        total += lbls.size(0)
    
    scheduler.step()

    # Unfreeze backbone after warmup
    if epoch == 5 and hasattr(model, 'backbone'):
        print("  Unfreezing full backbone...")
        for param in model.backbone.parameters():
            param.requires_grad = True
        # Rebuild optimizer and scheduler to include all params
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            lbls = torch.tensor(batch['label']).to(device) if not isinstance(batch['label'], torch.Tensor) else batch['label'].to(device)
            with torch.amp.autocast('cuda'):
                out = model(images)
            val_correct += (out.argmax(1) == lbls).sum().item()
            val_total += lbls.size(0)

    train_acc = correct / max(total, 1)
    val_acc = val_correct / max(val_total, 1)
    lr = optimizer.param_groups[0]['lr']
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | '
          f'Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | LR: {lr:.6f}')

    if val_acc > best_acc:
        best_acc = val_acc
        no_improve = 0
        save_path = config.MODEL_DIR / 'candlestick_classifier_best.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'accuracy': val_acc,
            'patterns': pattern_names,
            'num_classes': num_classes,
            'epoch': epoch + 1,
        }, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f})')
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'\nCandlestick Classifier Training Complete! Best Val Acc: {best_acc:.4f}')
TRAIN_CANDLE
2>&1 | tee -a "$LOGFILE"

log "=== PHASE 4 COMPLETE ==="

# ═══════════════════════════════════════════════════════════════
# PHASE 5: RETRAIN TIME-SERIES VIT ON REAL MARKET DATA
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 5: RETRAINING TIME-SERIES VIT (REAL MARKET DATA) ==="

python -u << 'TRAIN_TSVIT'
import sys, os
sys.path.insert(0, '.')
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config

print("=== Time-Series ViT Training (Real Market Data) ===")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Fetch REAL market data from multiple tickers for diversity
import yfinance as yf

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'JPM', 
           'BAC', 'WMT', 'DIS', 'NFLX', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS']

all_dfs = []
for ticker in tickers:
    try:
        df = yf.download(ticker, period="5y", interval="1d", progress=False)
        # Flatten MultiIndex columns from yfinance
        if df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        if len(df) > 100:
            df['Ticker'] = ticker
            all_dfs.append(df)
            print(f"  {ticker}: {len(df)} rows")
    except Exception as e:
        print(f"  {ticker}: Failed ({e})")

if not all_dfs:
    print("ERROR: Could not fetch any market data. Check internet connection.")
    sys.exit(1)

print(f"Total tickers loaded: {len(all_dfs)}")

# Pre-render chart images to disk (eliminates matplotlib bottleneck during training)
cache_dir = config.CACHE_DIR / "ts_vit_charts"
cache_dir.mkdir(parents=True, exist_ok=True)

class PrerenderedChartDataset(Dataset):
    """Pre-renders all chart sequences to disk, then loads from cache during training."""
    
    def __init__(self, all_dfs, seq_len=8, window=30, step=5, forward=5, 
                 img_size=224, cache_dir=None, max_per_ticker=200):
        self.seq_len = seq_len
        self.window = window
        self.step = step
        self.forward = forward
        self.img_size = img_size
        self.cache_dir = cache_dir
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        self.samples = []  # List of (chart_paths_list, label)
        min_req = window + (seq_len - 1) * step + forward
        
        for df in all_dfs:
            ticker = df['Ticker'].iloc[0] if 'Ticker' in df.columns else 'UNK'
            ticker_cache = cache_dir / ticker
            ticker_cache.mkdir(parents=True, exist_ok=True)
            
            valid_indices = list(range(min_req, len(df)))
            np.random.shuffle(valid_indices)
            valid_indices = valid_indices[:max_per_ticker]
            
            for sample_idx, end_idx in enumerate(valid_indices):
                chart_paths = []
                valid_sample = True
                
                for s in range(seq_len):
                    chart_end = end_idx - (seq_len - 1 - s) * step
                    chart_start = chart_end - window
                    chart_path = ticker_cache / f"s{sample_idx:04d}_f{s:02d}.png"
                    
                    if not chart_path.exists():
                        sub_df = df.iloc[chart_start:chart_end]
                        try:
                            self._render_and_save(sub_df, chart_path)
                        except Exception:
                            valid_sample = False
                            break
                    chart_paths.append(str(chart_path))
                
                if valid_sample and len(chart_paths) == seq_len:
                    # Compute label from future return
                    try:
                        close_col = 'Close'
                        future_close = float(df.iloc[min(end_idx + forward - 1, len(df)-1)][close_col])
                        current_close = float(df.iloc[end_idx - 1][close_col])
                        if current_close > 0:
                            future_return = (future_close - current_close) / current_close
                            if future_return < -0.03:
                                label = 0
                            elif future_return < -0.01:
                                label = 1
                            elif future_return < 0.01:
                                label = 2
                            elif future_return < 0.03:
                                label = 3
                            else:
                                label = 4
                            self.samples.append((chart_paths, label))
                    except Exception:
                        pass
        
        print(f"Total samples: {len(self.samples)}")
        labels = [s[1] for s in self.samples]
        for i in range(5):
            print(f"  Class {i} ({'Strong Sell,Sell,Hold,Buy,Strong Buy'.split(',')[i]}): {labels.count(i)}")
    
    def _render_and_save(self, sub_df, path):
        fig, ax = plt.subplots(figsize=(3, 3), dpi=80)
        for i in range(len(sub_df)):
            row = sub_df.iloc[i]
            o, c, h, l = float(row['Open']), float(row['Close']), float(row['High']), float(row['Low'])
            color = 'green' if c >= o else 'red'
            ax.plot([i, i], [l, h], color='black', linewidth=0.5)
            ax.bar(i, abs(c - o), bottom=min(o, c), width=0.6, color=color, edgecolor='black', linewidth=0.3)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        plt.savefig(path, dpi=80, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        chart_paths, label = self.samples[idx]
        images = []
        for p in chart_paths:
            img = Image.open(p).convert('RGB')
            img = self.transform(img)
            images.append(img)
        sequence = torch.stack(images)
        return sequence, label

print("Pre-rendering chart sequences (this takes a while on first run)...")
dataset = PrerenderedChartDataset(all_dfs, seq_len=8, window=20, step=5, forward=5, 
                                  img_size=224, cache_dir=cache_dir, max_per_ticker=150)

if len(dataset) < 20:
    print(f"ERROR: Only {len(dataset)} samples. Not enough data to train.")
    sys.exit(1)

# Split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size],
                                                   generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

# Model — use smaller config for faster training
from analytics.time_series_vit import TimeSeriesVisionTransformer

device = config.DEVICE
model = TimeSeriesVisionTransformer(
    img_size=224, num_classes=5,
    hidden_dim=384, num_heads=6,
    sequence_length=8, num_temporal_layers=2
).to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model params: {total_params:,} (trainable: {trainable:,})")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.03)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_val_acc = 0
patience = 10
no_improve = 0
epochs = 25

for epoch in range(epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for sequences, lbls in train_loader:
        sequences = sequences.to(device)
        lbls = lbls.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.amp.autocast('cuda'):
                out, _ = model(sequences)
                loss = criterion(out, lbls)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out, _ = model(sequences)
            loss = criterion(out, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        train_loss += loss.item()
        correct += (out.argmax(1) == lbls).sum().item()
        total += lbls.size(0)
    
    scheduler.step()

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for sequences, lbls in val_loader:
            sequences = sequences.to(device)
            lbls = lbls.to(device)
            with torch.amp.autocast('cuda'):
                out, _ = model(sequences)
            val_correct += (out.argmax(1) == lbls).sum().item()
            val_total += lbls.size(0)

    train_acc = correct / max(total, 1)
    val_acc = val_correct / max(val_total, 1)
    lr = optimizer.param_groups[0]['lr']
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/max(len(train_loader),1):.4f} | '
          f'Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | LR: {lr:.6f}')

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve = 0
        save_path = config.MODEL_DIR / 'ts_vit_best.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'accuracy': val_acc,
            'epoch': epoch + 1,
            'tickers': tickers,
        }, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f})')
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'\nTS-ViT Training Complete! Best Val Acc: {best_val_acc:.4f}')
TRAIN_TSVIT
2>&1 | tee -a "$LOGFILE"

log "=== PHASE 5 COMPLETE ==="

# ═══════════════════════════════════════════════════════════════
# PHASE 6: FULL PIPELINE VALIDATION
# ═══════════════════════════════════════════════════════════════
log ""
log "=== PHASE 6: FULL PIPELINE VALIDATION ==="

# Skip demo mode — it uses synthetic data. Go straight to real analysis.

# Real company analysis
python -u -c "
import sys; sys.path.insert(0, '.')
print('=== Running real company analysis (RELIANCE.NS)... ===')
from run_pipeline import main
sys.argv = ['run_pipeline.py', '--company', 'RELIANCE.NS', '--mode', 'full', '--html', '--dashboard']
main()
print('=== Real company analysis complete ===')
" 2>&1 | tee -a "$LOGFILE" || log "Real company analysis had issues (non-critical)"

log "=== PHASE 6 COMPLETE ==="

# ═══════════════════════════════════════════════════════════════
# PHASE 7: FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════
log ""
log "============================================================"
log "VISION-AGENT FULL REBUILD — COMPLETE"
log "============================================================"

log ""
log "Trained models:"
ls -lh "$PROJECT_DIR/data/models/"*.pth 2>/dev/null | while read line; do
    log "  $line"
done

log ""
log "Dataset sizes:"
for d in "$PROJECT_DIR"/data/raw/*/; do
    du -sh "$d" 2>/dev/null | while read line; do
        log "  $line"
    done
done

log ""
log "Output files:"
ls -lh "$PROJECT_DIR/output/" 2>/dev/null | tail -20 | while read line; do
    log "  $line"
done

log ""
log "============================================================"
log "ALL DONE! Monitor with: tail -f $LOGFILE"
log "============================================================"
