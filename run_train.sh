#!/bin/bash
# ============================================================
# Vision-Agent: Training Script (Re-run with fixes)
# ============================================================
set -e

export PROJECT_DIR="/root/Hackathon/ss"
export LOGFILE="$PROJECT_DIR/output/train.log"
export VENV="$PROJECT_DIR/.venv/bin/activate"

cd "$PROJECT_DIR"
source "$VENV"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOGFILE"
}

log "============================================================"
log "TRAINING PIPELINE — STARTED"
log "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")')"
log "============================================================"

# ─── PHASE 1: Train Chart Type Classifier ───────────────────
log ""
log "=== PHASE 1: TRAINING CHART CLASSIFIER ==="

python -u -c "
import sys, os
sys.path.insert(0, '.')
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config
from vision.chart_interpreter import ChartTypeClassifier

print('=== Chart Type Classifier Training ===')
print(f'Device: {config.DEVICE}')

chart_types = config.CHART_TYPES
synth_chart_dir = config.PROCESSED_DATA_DIR / 'chart_classifier'
synth_chart_dir.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)
samples_per_type = 200
img_paths = []
labels = []

for type_idx, chart_type in enumerate(chart_types):
    type_dir = synth_chart_dir / chart_type
    type_dir.mkdir(exist_ok=True)
    for i in range(samples_per_type):
        fpath = type_dir / f'{chart_type}_{i:04d}.png'
        if fpath.exists():
            img_paths.append(str(fpath))
            labels.append(type_idx)
            continue
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.arange(10)
        if chart_type == 'line':
            ax.plot(x, np.cumsum(np.random.randn(10)), linewidth=np.random.uniform(1, 3))
        elif chart_type == 'bar':
            ax.bar(x, np.random.rand(10) * 100)
        elif chart_type == 'candlestick':
            for j in x:
                o, c = sorted(np.random.rand(2) * 100)
                h = c + np.random.rand() * 10
                l_val = o - np.random.rand() * 10
                color = 'green' if c > o else 'red'
                ax.plot([j, j], [l_val, h], color='black', linewidth=0.5)
                ax.plot([j, j], [o, c], color=color, linewidth=3)
        elif chart_type == 'pie':
            ax.pie(np.random.rand(5), labels=[f'S{k}' for k in range(5)])
        elif chart_type == 'scatter':
            ax.scatter(np.random.rand(30), np.random.rand(30))
        elif chart_type == 'area':
            ax.fill_between(x, np.cumsum(np.random.randn(10)) + 50, alpha=0.5)
        elif chart_type == 'histogram':
            ax.hist(np.random.randn(200), bins=20)
        elif chart_type == 'heatmap':
            ax.imshow(np.random.rand(5, 5), cmap='viridis')
        elif chart_type == 'waterfall':
            vals = np.random.randn(8) * 20
            cum = np.cumsum(vals)
            colors = ['green' if v > 0 else 'red' for v in vals]
            ax.bar(range(8), vals, bottom=np.concatenate([[0], cum[:-1]]), color=colors)
        elif chart_type == 'treemap':
            ax.bar(range(6), sorted(np.random.rand(6) * 100, reverse=True))
        ax.set_title(chart_type.replace('_', ' ').title())
        plt.savefig(fpath, dpi=72, bbox_inches='tight')
        plt.close()
        img_paths.append(str(fpath))
        labels.append(type_idx)

print(f'Generated {len(img_paths)} chart images across {len(chart_types)} types')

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
        return {'image': img, 'label': self.labels[idx]}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(0.3),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

indices = list(range(len(img_paths)))
np.random.shuffle(indices)
split = int(0.8 * len(indices))
train_idx, val_idx = indices[:split], indices[split:]

train_ds = ChartImageDataset([img_paths[i] for i in train_idx], [labels[i] for i in train_idx], transform)
val_ds = ChartImageDataset([img_paths[i] for i in val_idx], [labels[i] for i in val_idx], val_transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

device = config.DEVICE
model = ChartTypeClassifier(num_classes=len(chart_types)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
criterion = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_acc = 0
epochs = 25
for epoch in range(epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for batch in train_loader:
        images = batch['image'].to(device)
        lbls = torch.tensor(batch['label']).to(device)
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

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            lbls = torch.tensor(batch['label']).to(device)
            with torch.amp.autocast('cuda'):
                out = model(images)
            val_correct += (out.argmax(1) == lbls).sum().item()
            val_total += lbls.size(0)

    train_acc = correct / total
    val_acc = val_correct / val_total
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}')

    if val_acc > best_acc:
        best_acc = val_acc
        save_path = config.MODEL_DIR / 'chart_classifier_best.pth'
        torch.save({'model_state_dict': model.state_dict(), 'accuracy': val_acc, 'chart_types': chart_types}, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f}) to {save_path}')

print(f'Chart Classifier Training Complete! Best Val Acc: {best_acc:.4f}')
" 2>&1 | tee -a "$LOGFILE"

log "=== PHASE 1 COMPLETE ==="

# ─── PHASE 2: Train Candlestick Pattern Classifier ──────────
log ""
log "=== PHASE 2: TRAINING CANDLESTICK PATTERN CLASSIFIER ==="

python -u -c "
import sys
sys.path.insert(0, '.')
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config
from vision.candlestick_detector import CandlestickPatternClassifier

print('=== Candlestick Pattern Classifier Training ===')

patterns = config.MODELS['candlestick_detector']['patterns']
num_classes = len(patterns)
print(f'Training for {num_classes} pattern classes')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

synth_dir = config.PROCESSED_DATA_DIR / 'candlestick_patterns'
synth_dir.mkdir(parents=True, exist_ok=True)

np.random.seed(42)
img_paths = []
labels = []
samples_per_pattern = 150

for p_idx, pattern_name in enumerate(patterns):
    pdir = synth_dir / pattern_name
    pdir.mkdir(exist_ok=True)
    for i in range(samples_per_pattern):
        fpath = pdir / f'{pattern_name}_{i:04d}.png'
        if fpath.exists():
            img_paths.append(str(fpath))
            labels.append(p_idx)
            continue
        fig, ax = plt.subplots(figsize=(3, 3))
        n_candles = np.random.randint(3, 12)
        base = 100 + np.random.randn() * 20
        for c in range(n_candles):
            body = np.random.randn() * 5
            o = base + np.random.randn() * 2
            cl = o + body
            h = max(o, cl) + abs(np.random.randn()) * 3
            l_val = min(o, cl) - abs(np.random.randn()) * 3
            color = 'green' if cl > o else 'red'
            ax.plot([c, c], [l_val, h], color='black', linewidth=0.8)
            ax.bar(c, cl - o, bottom=o, width=0.6, color=color, edgecolor='black', linewidth=0.5)
            base = cl
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.savefig(fpath, dpi=72, bbox_inches='tight')
        plt.close()
        img_paths.append(str(fpath))
        labels.append(p_idx)

print(f'Generated {len(img_paths)} candlestick pattern images')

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

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(0.3),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

indices = list(range(len(img_paths)))
np.random.shuffle(indices)
split = int(0.8 * len(indices))
train_idx, val_idx = indices[:split], indices[split:]

train_ds = PatternDataset([img_paths[i] for i in train_idx], [labels[i] for i in train_idx], transform)
val_ds = PatternDataset([img_paths[i] for i in val_idx], [labels[i] for i in val_idx], val_transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

device = config.DEVICE
model = CandlestickPatternClassifier(num_classes=num_classes).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
criterion = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_acc = 0
epochs = 25
for epoch in range(epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for batch in train_loader:
        images = batch['image'].to(device)
        lbls = torch.tensor(batch['label']).to(device)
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

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            lbls = torch.tensor(batch['label']).to(device)
            with torch.amp.autocast('cuda'):
                out = model(images)
            val_correct += (out.argmax(1) == lbls).sum().item()
            val_total += lbls.size(0)

    train_acc = correct / total
    val_acc = val_correct / val_total
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}')

    if val_acc > best_acc:
        best_acc = val_acc
        save_path = config.MODEL_DIR / 'candlestick_classifier_best.pth'
        torch.save({'model_state_dict': model.state_dict(), 'accuracy': val_acc, 'patterns': patterns}, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f})')

print(f'Candlestick Classifier Training Complete! Best Val Acc: {best_acc:.4f}')
" 2>&1 | tee -a "$LOGFILE"

log "=== PHASE 2 COMPLETE ==="

# ─── PHASE 3: Train Time-Series ViT ─────────────────────────
log ""
log "=== PHASE 3: TRAINING TIME-SERIES VIT ==="

python -u -c "
import sys
sys.path.insert(0, '.')
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config
from analytics.time_series_vit import TimeSeriesVisionTransformer

print('=== Time-Series Vision Transformer Training ===')

ohlcv_path = config.PROCESSED_DATA_DIR / 'synthetic' / 'synthetic_ohlcv.csv'
df = pd.read_csv(ohlcv_path, index_col=0, parse_dates=True)
print(f'Loaded OHLCV data: {len(df)} rows')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class TemporalChartDataset(Dataset):
    def __init__(self, df, seq_len=8, window=20, step=5, forward=5, img_size=224):
        self.df = df
        self.seq_len = seq_len
        self.window = window
        self.step = step
        self.forward = forward
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        min_req = window + (seq_len - 1) * step + forward
        self.valid_indices = list(range(min_req, len(df)))

    def __len__(self):
        return min(len(self.valid_indices), 400)

    def _render_chart(self, sub_df):
        fig, ax = plt.subplots(figsize=(3, 3))
        for i, (_, row) in enumerate(sub_df.iterrows()):
            color = 'green' if row['Close'] >= row['Open'] else 'red'
            ax.plot([i, i], [row['Low'], row['High']], color='black', linewidth=0.5)
            ax.bar(i, row['Close'] - row['Open'], bottom=row['Open'], width=0.6, color=color)
        ax.set_xticks([]); ax.set_yticks([])
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        img = Image.frombytes('RGBA', (w, h), fig.canvas.buffer_rgba()).convert('RGB')
        plt.close(fig)
        return img

    def __getitem__(self, idx):
        end_idx = self.valid_indices[idx]
        images = []
        for s in range(self.seq_len):
            chart_end = end_idx - (self.seq_len - 1 - s) * self.step
            chart_start = chart_end - self.window
            sub_df = self.df.iloc[chart_start:chart_end]
            img = self._render_chart(sub_df)
            img = self.transform(img)
            images.append(img)
        sequence = torch.stack(images)

        future_return = (self.df.iloc[end_idx + self.forward - 1]['Close'] - self.df.iloc[end_idx - 1]['Close']) / self.df.iloc[end_idx - 1]['Close']
        if future_return < -0.03: label = 0
        elif future_return < -0.01: label = 1
        elif future_return < 0.01: label = 2
        elif future_return < 0.03: label = 3
        else: label = 4

        return sequence, label

dataset = TemporalChartDataset(df, seq_len=8, window=20, step=5, forward=5)
print(f'Dataset size: {len(dataset)}')

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

device = config.DEVICE
model = TimeSeriesVisionTransformer(
    sequence_length=8,
    num_classes=5,
    img_size=224
).to(device)

print(f'Model params: {sum(p.numel() for p in model.parameters()):,}')

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
criterion = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

best_val_acc = 0
epochs = 15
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
            scaler.step(optimizer)
            scaler.update()
        else:
            out, _ = model(sequences)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
        train_loss += loss.item()
        correct += (out.argmax(1) == lbls).sum().item()
        total += lbls.size(0)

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
    print(f'Epoch {epoch+1}/{epochs} | Loss: {train_loss/max(len(train_loader),1):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}')

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_path = config.MODEL_DIR / 'ts_vit_best.pth'
        torch.save({'model_state_dict': model.state_dict(), 'accuracy': val_acc}, save_path)
        print(f'  -> Saved best model (acc={val_acc:.4f})')

print(f'TS-ViT Training Complete! Best Val Acc: {best_val_acc:.4f}')
" 2>&1 | tee -a "$LOGFILE"

log "=== PHASE 3 COMPLETE ==="

# ─── PHASE 4: Full validation ───────────────────────────────
log ""
log "=== PHASE 4: FINAL VALIDATION ==="

python -u -c "
import sys; sys.path.insert(0, '.')
print('Running demo pipeline...')
from run_pipeline import main
sys.argv = ['run_pipeline.py', '--demo']
main()
print('Demo pipeline PASSED')
" 2>&1 | tee -a "$LOGFILE"

log ""
log "============================================================"
log "TRAINING PIPELINE — ALL COMPLETE"
log "============================================================"
log ""

# Summary
log "Trained models:"
find "$PROJECT_DIR/data/models" -name "*.pth" -exec ls -lh {} \; 2>/dev/null | while read line; do
    log "  $line"
done

log ""
log "Dataset sizes:"
du -sh "$PROJECT_DIR/data/raw/"* 2>/dev/null | while read line; do
    log "  $line"
done

log ""
log "ALL DONE — Training complete!"
