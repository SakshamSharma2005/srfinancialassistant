"""
Time-Series Vision Transformer — Analyzes sequences of charts over time.

Unlike standard vision models that look at a single frame, this model
processes a temporal SEQUENCE of chart images to detect:
- Trend acceleration/deceleration
- Pattern evolution over time
- Historical context for current signals

Implements a Vision Transformer with temporal attention across frames.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)


class PatchEmbedding(nn.Module):
    """Convert image into patch embeddings."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, num_patches, embed_dim]
        x = self.proj(x)  # [B, embed_dim, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        return x


class TemporalAttentionBlock(nn.Module):
    """
    Attention block that operates across time steps.
    Given embeddings from T time steps, computes temporal relationships.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, embed_dim] — T temporal frames
        residual = x
        x = self.norm1(x)
        attn_out, attn_weights = self.temporal_attn(x, x, x)
        x = residual + attn_out

        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)

        return x


class TimeSeriesVisionTransformer(nn.Module):
    """
    Vision Transformer that processes a SEQUENCE of chart images over time.

    Architecture:
    1. Each chart image is encoded by a frozen/fine-tuned ViT backbone -> spatial embedding
    2. Spatial embeddings are passed through temporal attention layers
    3. A classification/regression head produces the final prediction

    This allows the model to see patterns like:
    - "The RSI has been declining over the past 5 charts"
    - "Volume is increasing while price stalls — divergence"
    - "The bullish pattern is forming in the context of a macro uptrend"
    """

    def __init__(
        self,
        sequence_length: int = None,
        hidden_dim: int = None,
        num_heads: int = None,
        num_temporal_layers: int = None,
        num_classes: int = 5,  # Strong Buy, Buy, Hold, Sell, Strong Sell
        img_size: int = 224,
    ):
        super().__init__()
        cfg = config.MODELS["ts_vision_transformer"]
        if sequence_length is None:
            sequence_length = cfg["sequence_length"]
        if hidden_dim is None:
            hidden_dim = cfg["hidden_dim"]
        if num_heads is None:
            num_heads = cfg["num_heads"]
        if num_temporal_layers is None:
            num_temporal_layers = cfg["num_layers"]

        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim

        # Spatial encoder: ViT backbone for each frame
        try:
            import timm
            self.spatial_encoder = timm.create_model(
                "vit_base_patch16_224", pretrained=True, num_classes=0,
            )
            spatial_dim = self.spatial_encoder.num_features
        except Exception:
            logger.warning("timm not available, using simple CNN backbone")
            self.spatial_encoder = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            spatial_dim = 64

        # Project spatial features to temporal dimension
        self.spatial_proj = nn.Linear(spatial_dim, hidden_dim)

        # Temporal position encoding
        self.temporal_pos_embed = nn.Parameter(
            torch.randn(1, sequence_length, hidden_dim) * 0.02
        )

        # CLS token for sequence-level classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # Temporal attention layers
        self.temporal_layers = nn.ModuleList([
            TemporalAttentionBlock(hidden_dim, num_heads)
            for _ in range(num_temporal_layers)
        ])

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

        # Trend regression head (for predicting price direction strength)
        self.trend_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Tanh(),  # Output in [-1, 1]: -1 = strong bearish, +1 = strong bullish
        )

    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Encode a single chart image frame."""
        with torch.no_grad():
            spatial_features = self.spatial_encoder(frame)
        return self.spatial_proj(spatial_features)

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            frames: [B, T, C, H, W] — sequence of T chart images

        Returns:
            classification: [B, num_classes] — Buy/Sell/Hold logits
            trend_score: [B, 1] — Continuous trend strength [-1, 1]
        """
        B, T, C, H, W = frames.shape

        # Encode each frame spatially
        frame_embeddings = []
        for t in range(T):
            emb = self.encode_frame(frames[:, t])  # [B, hidden_dim]
            frame_embeddings.append(emb)

        x = torch.stack(frame_embeddings, dim=1)  # [B, T, hidden_dim]

        # Add temporal position encoding
        x = x + self.temporal_pos_embed[:, :T, :]

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, hidden_dim]
        x = torch.cat([cls_tokens, x], dim=1)  # [B, T+1, hidden_dim]

        # Temporal attention
        for layer in self.temporal_layers:
            x = layer(x)

        # Use CLS token output for classification
        cls_output = x[:, 0]  # [B, hidden_dim]

        classification = self.head(cls_output)
        trend_score = self.trend_head(cls_output)

        return classification, trend_score

    def predict(self, frames: torch.Tensor) -> Dict[str, Any]:
        """Run prediction and return structured results."""
        self.eval()
        with torch.no_grad():
            cls_logits, trend = self.forward(frames)
            probs = F.softmax(cls_logits, dim=-1)

        labels = ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]
        pred_idx = probs.argmax(dim=-1).item()

        return {
            "prediction": labels[pred_idx],
            "confidence": probs[0, pred_idx].item(),
            "probabilities": {labels[i]: probs[0, i].item() for i in range(len(labels))},
            "trend_score": trend.item(),
            "trend_direction": "bullish" if trend.item() > 0 else "bearish",
            "trend_strength": abs(trend.item()),
        }


class ChartSequenceBuilder:
    """
    Builds temporal sequences of chart images for the Time-Series ViT.
    Can generate charts from OHLCV data at different time windows.
    """

    def __init__(self, sequence_length: int = None, img_size: int = 224):
        if sequence_length is None:
            sequence_length = config.MODELS["ts_vision_transformer"]["sequence_length"]
        self.sequence_length = sequence_length
        self.img_size = img_size

    def build_from_ohlcv(
        self, df, window_size: int = 30, step_size: int = 5,
    ) -> List[Image.Image]:
        """
        Generate a sequence of candlestick chart images from OHLCV data.
        Each image covers `window_size` days, stepping `step_size` days.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from io import BytesIO

        charts = []
        total_steps = min(self.sequence_length, (len(df) - window_size) // step_size)

        for i in range(total_steps):
            start = len(df) - window_size - (total_steps - 1 - i) * step_size
            end = start + window_size
            window = df.iloc[max(0, start):end]

            fig, ax = plt.subplots(figsize=(4, 3), dpi=72)

            # Plot candlestick-style chart
            for j, (idx, row) in enumerate(window.iterrows()):
                color = "#26a69a" if row["Close"] >= row["Open"] else "#ef5350"
                ax.plot([j, j], [row["Low"], row["High"]], color=color, linewidth=0.5)
                ax.plot([j, j], [row["Open"], row["Close"]], color=color, linewidth=2.5)

            ax.set_xlim(-1, len(window))
            ax.axis("off")
            plt.tight_layout(pad=0)

            buf = BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            img = Image.open(buf).convert("RGB").resize((self.img_size, self.img_size))
            charts.append(img)

        return charts

    def images_to_tensor(self, images: List[Image.Image]) -> torch.Tensor:
        """Convert list of PIL images to tensor [1, T, C, H, W]."""
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        tensors = [transform(img) for img in images]

        # Pad if needed
        while len(tensors) < self.sequence_length:
            tensors.insert(0, torch.zeros_like(tensors[0]))

        # Truncate if needed
        tensors = tensors[-self.sequence_length:]

        return torch.stack(tensors).unsqueeze(0)  # [1, T, C, H, W]
