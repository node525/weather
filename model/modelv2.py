"""Weather classification baseline model.

Architecture (frozen ViT → BiLSTM → Transformer → Classifier)::

    Image (B, 3, 224, 224)
        │
        ▼  ViT-B/16  [frozen, local weights]
    Patch tokens (B, 196, 768)
        │
        ▼  BiLSTM
    Sequence (B, 196, H*2)
        │
        ▼  TransformerEncoder  [hand-written self-attention block]
    Contextualised (B, 196, H*2)
        │
        ▼  Mean pool → Linear → ReLU → Dropout → Linear
    Logits (B, num_classes)
"""

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel
from utils.others import create_logger
import os
import re


import logging
create_logger(os.path.join("datas/logs", 'train_vit.log'))


# ═══════════════════════════════════════════════════════════════════════
# Building blocks
# ═══════════════════════════════════════════════════════════════════════

class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head scaled dot-product attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: ``(B, L, d_model)`` → ``(B, L, d_model)``."""
        B, L, _ = x.shape

        # Linear projections → reshape to (B, n_heads, L, d_k)
        q = self.W_q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = (q @ k.transpose(-2, -1)) / self.scale  # (B, n_heads, L, L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum → concat heads → output projection
        out = attn_weights @ v                        # (B, n_heads, L, d_k)
        out = out.transpose(1, 2).contiguous()        # (B, L, n_heads, d_k)
        out = out.view(B, L, self.d_model)            # (B, L, d_model)
        return self.W_o(out)


class TransformerEncoderBlock(nn.Module):
    """One Transformer encoder block: MHA + FFN, both with residual + LayerNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(self.norm1(x))
        x = x + attn_out
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out
        return x


class TransformerEncoder(nn.Module):
    """Stack of :class:`TransformerEncoderBlock`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 2048,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# ═══════════════════════════════════════════════════════════════════════
# LoRA (Low-Rank Adaptation)
# ═══════════════════════════════════════════════════════════════════════

class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for ``nn.Linear``.

    W′ = W + (α / r) · B @ A

    where A ∈ ℝ^(r × in_features), B ∈ ℝ^(out_features × r), r ≪ min(in, out).

    At initialisation B is zero, so the adapter contributes nothing until
    training begins — the model behaves identically to the pre-trained
    backbone at step 0.

    Args:
        in_features:    input dimension.
        out_features:   output dimension.
        r:              rank of the low-rank decomposition (default 8).
        alpha:          scaling factor (default 16).  Output is scaled by α/r.
        dropout:        dropout probability applied to the LoRA input.
        bias:           whether the wrapped ``nn.Linear`` has a bias term.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # ---- Frozen base weight ----
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        # ---- Trainable low-rank matrices ----
        # A: (r,  in_features)  — down-projection
        # B: (out_features, r)  — up-projection
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        # Init: Kaiming uniform for A, zeros for B → ΔW starts at 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False  # tracks merge state for inference

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: base path + LoRA path (skipped when merged)."""
        base = self.linear(x)

        if self.merged:
            return base

        # LoRA path:  x → dropout → A↓ → B↑ → scale
        lora_out = F.linear(
            F.linear(self.lora_dropout(x), self.lora_A),
            self.lora_B,
        ) * self.scaling

        return base + lora_out

    def merge(self) -> None:
        """Fold LoRA weights into the base weight for zero-overhead inference.

        W ← W + (α / r) · (B @ A)
        """
        if not self.merged:
            delta = self.scaling * (self.lora_B.data @ self.lora_A.data)
            self.linear.weight.data += delta
            self.merged = True

    def unmerge(self) -> None:
        """Revert the merge so training / further fine-tuning can resume."""
        if self.merged:
            delta = self.scaling * (self.lora_B.data @ self.lora_A.data)
            self.linear.weight.data -= delta
            self.merged = False

    @property
    def weight(self) -> torch.Tensor:
        """Effective weight (base + LoRA) for inspection."""
        w = self.linear.weight.data
        if not self.merged:
            w = w + self.scaling * (self.lora_B.data @ self.lora_A.data)
        return w

    @property
    def bias(self):
        """Expose the base linear layer's bias."""
        return self.linear.bias

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ) -> 'LoRALinear':
        """Create a :class:`LoRALinear` from an existing ``nn.Linear``,
        copying its weights into the frozen base."""
        lora = cls(
            linear.in_features,
            linear.out_features,
            r=r,
            alpha=alpha,
            dropout=dropout,
            bias=linear.bias is not None,
        )
        lora.linear.load_state_dict(linear.state_dict())
        return lora


def _inject_lora_to_vit(
    vit: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] = (
        '.self_attn.q_proj',
        '.self_attn.v_proj',
    ),
    verbose: bool = True,
) -> nn.Module:
    """Recursively replace targeted ``nn.Linear`` layers inside *vit* with
    :class:`LoRALinear`.

    Targets are identified by matching the **end** of the fully-qualified
    module name against *target_suffixes*.  For CLIPVisionModel the
    attention projections live at paths like::

        vision_model.encoder.layers.0.self_attn.q_proj
        vision_model.encoder.layers.0.self_attn.k_proj
        vision_model.encoder.layers.0.self_attn.v_proj
        vision_model.encoder.layers.0.self_attn.out_proj

    For HuggingFace ViT-B/16, use instead::

        '.attention.attention.query',
        '.attention.attention.value',

    Args:
        vit:              the vision model (e.g. ``CLIPVisionModel`` instance).
        r:                LoRA rank.
        alpha:            LoRA alpha.
        dropout:          dropout on the LoRA input.
        target_suffixes:  name suffixes that identify target layers.
        verbose:          log each replacement.

    Returns:
        The same *vit* module (mutated in place).
    """
    replacements: list[str] = []

    # --- find the total number of transformer layers ------------------
    layer_indices: set[int] = set()
    for module_name, module in vit.named_modules():
        for child_name, child in list(module.named_children()):
            full_name = f'{module_name}.{child_name}' if module_name else child_name
            if isinstance(child, nn.Linear) and any(
                full_name.endswith(suffix) for suffix in target_suffixes
            ):
                m = re.search(r'\.layers?\.(\d+)\.', full_name)
                if m is not None:
                    layer_indices.add(int(m.group(1)))

    if not layer_indices:
        logging.warning('[LoRA] No layers matched — nothing injected.')
        return vit

    last_two = sorted(layer_indices)[-2:]  # indices of the final two layers
    # ----------------------------------------------------------------

    for module_name, module in vit.named_modules():
        for child_name, child in list(module.named_children()):
            full_name = f'{module_name}.{child_name}' if module_name else child_name

            if isinstance(child, nn.Linear) and any(
                full_name.endswith(suffix) for suffix in target_suffixes
            ):
                m = re.search(r'\.layers?\.(\d+)\.', full_name)
                if m is None or int(m.group(1)) not in last_two:
                    continue

                lora = LoRALinear.from_linear(
                    child, r=r, alpha=alpha, dropout=dropout,
                )
                setattr(module, child_name, lora)
                replacements.append(
                    f'{full_name}  [{child.in_features}→{child.out_features}, r={r}]'
                )

    if verbose:
        logging.info(f'[LoRA] Injected {len(replacements)} layers into ViT '
                     f'(last-two layer indices: {last_two}):')
        for rep in replacements:
            logging.info(f'  • {rep}')

    return vit


# ═══════════════════════════════════════════════════════════════════════
# Baseline model
# ═══════════════════════════════════════════════════════════════════════

class WeatherBaseline(nn.Module):
    """Baseline: frozen ViT → BiLSTM → Transformer → Classifier.

    Args:
        vit_path:       local path to pretrained ViT weights (e.g.
                        ``'datas/vit-base-patch16-224'``).
        num_classes:    output classes (default 2: sunny / thunder).
        lstm_hidden:    BiLSTM hidden size per direction.
        lstm_layers:    number of BiLSTM layers.
        n_heads:        transformer attention heads.
        d_ff:           transformer feed-forward hidden size.
        n_tf_layers:    number of transformer encoder blocks.
        dropout:        dropout rate applied throughout.
    """

    def __init__(
        self,
        vit_path: str = 'datas/vit-base-patch16-224',
        num_classes: int = 4,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_tf_layers: int = 2,
        dropout: float = 0.3,
        # ── LoRA parameters ──
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        lora_vit_targets: tuple[str, ...] = (
            '.self_attn.q_proj',
            '.self_attn.v_proj',
        ),
    ) -> None:
        super().__init__()
        self._lora_enabled = use_lora

        # ---- 1. ViT feature extractor ----
        self.vit = CLIPVisionModel.from_pretrained(vit_path)

        if use_lora:
            # Inject LoRA adapters into ViT attention layers.
            # Base ViT weights stay frozen; only the low-rank matrices train.
            _inject_lora_to_vit(
                self.vit,
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_suffixes=lora_vit_targets,
            )
            # Freeze all original ViT params (LoRA params default to trainable)
            for name, param in self.vit.named_parameters():
                if 'lora_' not in name:
                    param.requires_grad = False
            self.vit.train()  # keep ViT in train mode so LoRA dropout is active
        else:
            # Original behaviour: fully frozen ViT in eval mode
            for param in self.vit.parameters():
                param.requires_grad = False
            self.vit.eval()

        vit_hidden = self.vit.config.hidden_size  # 768 for ViT-B/16

        # ---- 2. BiLSTM: 768 → (B, 196, lstm_hidden * 2) ----
        self.bilstm = nn.LSTM(
            input_size=vit_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        bilstm_out = lstm_hidden * 2  # bidirectional concat

        # ---- 3. Transformer encoder on BiLSTM outputs ----
        self.transformer = TransformerEncoder(
            d_model=bilstm_out,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_tf_layers,
            dropout=dropout,
        )

        # ---- 4. Classification head ----
        self.classifier = nn.Sequential(
            nn.LayerNorm(bilstm_out),
            nn.Linear(bilstm_out, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Store for inspection
        self.vit_hidden = vit_hidden
        self.bilstm_out = bilstm_out
        self.num_patches = (224 // 16) * (224 // 16)  # 196

    # ═══════════════════════════════════════════════════════════════════════
    # Noise / augmentation helpers (test-time augmentation)
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _add_brightness_noise(x: torch.Tensor) -> torch.Tensor:
        """Random brightness scaling per image in the batch.

        Each image is multiplied by a factor sampled uniformly from
        [0.6, 1.4], simulating under/over-exposure.
        """
        B = x.size(0)
        factor = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
        return x * factor

    @staticmethod
    def _add_snow_noise(x: torch.Tensor) -> torch.Tensor:
        """Add Gaussian "snow" noise (independent per pixel).

        The noise std is 0.06, which produces visible but not
        overwhelming grain — similar to sensor noise in low light.
        """
        noise = torch.randn_like(x) * 0.06
        return x + noise

    @staticmethod
    def _add_stripe_noise(x: torch.Tensor) -> torch.Tensor:
        """Add sinusoidal interference stripes (horizontal).

        Frequency and phase are randomised per forward pass to
        simulate rolling-shutter flicker or EM interference bands.
        """
        _, _, H, _ = x.shape
        freq = torch.randint(3, 12, (1,)).item()
        phase = torch.rand(1).item() * 2 * math.pi
        y = torch.linspace(0, 1, H, device=x.device)
        stripes = 0.05 * torch.sin(y * freq * 2 * math.pi + phase)
        return x + stripes.view(1, 1, H, 1)

    # ═══════════════════════════════════════════════════════════════════════
    # Forward pass
    # ═══════════════════════════════════════════════════════════════════════

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """Single forward pass (no augmentation).

        ``(B, 3, 224, 224)`` → logits ``(B, num_classes)``.
        """
        # ---- 1. ViT (frozen, or LoRA-tuned) ----
        if self._lora_enabled:
            vit_out = self.vit(x).last_hidden_state       # (B, 197, 768)
        else:
            with torch.no_grad():
                vit_out = self.vit(x).last_hidden_state   # (B, 197, 768)
        patches = vit_out[:, 1:, :]                        # drop CLS → (B, 196, 768)

        # ---- 2. BiLSTM ----
        seq, _ = self.bilstm(patches)                      # (B, 196, H*2)

        # ---- 3. Transformer self-attention ----
        ctx = self.transformer(seq)                        # (B, 196, H*2)

        # ---- 4. Pool & classify ----
        pooled = ctx.mean(dim=1)                           # (B, H*2)
        return self.classifier(pooled)                     # (B, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Test-time augmentation: average logits over three noise variants.

        Three corrupted copies are produced per image:
        1. brightness jitter   — random scaling factor
        2. snow (Gaussian)     — per-pixel Gaussian noise
        3. interference stripes — sinusoidal horizontal bands

        Each variant passes through the frozen ViT → BiLSTM →
        Transformer → classifier pipeline independently, then the
        four logit vectors (original + 3 augmentations) are averaged
        to produce the final output.
        """
        # Original clean pass
        logits_clean = self.forward_once(x)

        # Augmented passes
        logits_bright = self.forward_once(self._add_brightness_noise(x))
        logits_snow   = self.forward_once(self._add_snow_noise(x))
        logits_stripe = self.forward_once(self._add_stripe_noise(x))

        # Average all four branches
        return (logits_clean + logits_bright + logits_snow + logits_stripe) / 4.0

    # ═══════════════════════════════════════════════════════════════════
    # LoRA utilities
    # ═══════════════════════════════════════════════════════════════════

    def merge_lora(self) -> 'WeatherBaseline':
        """Fold all LoRA adapters into base ViT weights for zero-overhead
        inference.  Call before exporting or deploying."""
        for m in self.vit.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        return self

    def unmerge_lora(self) -> 'WeatherBaseline':
        """Revert :meth:`merge_lora` so training can resume."""
        for m in self.vit.modules():
            if isinstance(m, LoRALinear):
                m.unmerge()
        return self

    def save_lora(self, path: str) -> None:
        """Save **only** LoRA weights to *path* (tiny file, typically < 1 MB).

        Use alongside the base model checkpoint for compact storage.
        """
        lora_state = {
            n: p for n, p in self.state_dict().items()
            if 'lora_A' in n or 'lora_B' in n
        }
        torch.save(lora_state, path)

    def load_lora(self, path: str) -> None:
        """Load LoRA weights from a file saved by :meth:`save_lora`.

        The base model weights must already be loaded (e.g. from a
        standard checkpoint or ``from_pretrained``).
        """
        lora_state = torch.load(path, map_location='cpu', weights_only=True)
        missing, unexpected = self.load_state_dict(lora_state, strict=False)
        lora_missing = [k for k in missing if 'lora_' in k]
        if lora_missing:
            logging.info(f'[LoRA] Warning — missing LoRA keys: {lora_missing}')
        if unexpected:
            logging.info(f'[LoRA] Warning — unexpected keys: {unexpected}')
