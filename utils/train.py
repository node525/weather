"""Training harness for the weather-classification baseline.

Mirrors the reference trainer's key patterns:
- ``_batch_to_device`` with ``non_blocking=True`` for async CPU→GPU transfer.
- Per-epoch train / val / test loops with clear metric aggregation.
- ``EarlyStopping`` integration driven by validation accuracy.
- Checkpoint saving on improvement.
"""

import logging
import time
import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter

from model.model import WeatherBaseline
from utils.others import EarlyStopping, set_seed



class Trainer:
    """Trainer for :class:`WeatherBaseline`.

    Args:
        model:           the baseline model.
        train_loader:    training DataLoader.
        val_loader:      validation DataLoader.
        test_loader:     test DataLoader.
        device:          ``'cuda'`` or ``'cpu'``.
        checkpoint_dir:  directory for saving best model checkpoints.
        log_dir:         if given, create a :class:`SummaryWriter` under this
                         directory and record train/val curves to TensorBoard.
        lr:              initial learning rate.
        weight_decay:    AdamW weight decay.
        patience:        early-stopping patience (epochs).
        max_epochs:      hard upper bound on training epochs.
        log_interval:    log training metrics every N batches.
    """

    def __init__(
        self,
        model: WeatherBaseline,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: str = 'cuda',
        checkpoint_dir: str = 'datas/checkpoints/best_modelv1.pth',
        writer:Optional[SummaryWriter] = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        patience: int = 5,
        max_epochs: int = 50,
        log_interval: int = 100,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_interval = log_interval
        self.max_epochs = max_epochs

        # ---- Optimiser ----
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs,
        )

        # ---- Loss ----
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.15)

        # ---- TensorBoard ----
        self.writer = writer

        # ---- Early stopping ----
        self.checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
        self.early_stopping = EarlyStopping(
            checkpoint_path=self.checkpoint_dir,
            label='val',
            patience=patience,
            verbose=True,
        )

        # ---- State ----
        self.epoch: int = 0
        self.best_epoch: int = 0
        self.train_losses: List[float] = []
        self.train_accs: List[float] = []
        self.val_losses: List[float] = []
        self.val_accs: List[float] = []
        self.val_f1s: List[float] = []


    # ═══════════════════════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════════════════════

    def train(self) -> Dict[str, float]:
        """Run the full train → test pipeline.

        Returns a dict with ``best_epoch``, ``best_val_acc``, ``best_val_f1``,
        ``test_acc``, ``test_f1``.
        """
        set_seed(42)
        t0 = time.time()

        for epoch in tqdm(range(1, self.max_epochs + 1), desc="Training Progress"):
            self.epoch = epoch

            train_loss, train_acc = self._train_one_epoch()
            val_loss, val_acc, val_f1 = self._evaluate(self.val_loader)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            self.val_f1s.append(val_f1)

            # ---- TensorBoard ----
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Acc/train', train_acc, epoch)
                self.writer.add_scalar('Acc/val', val_acc, epoch)
                self.writer.add_scalar('F1/val', val_f1, epoch)

            logging.info(
                f'Epoch {epoch:3d}/{self.max_epochs} | '
                f'train loss {train_loss:.4f} | train acc {train_acc:.4f} | '
                f'val loss {val_loss:.4f} | val acc {val_acc:.4f} | val f1 {val_f1:.4f}'
            )

            self.scheduler.step()

            # Early stopping check (driven by val F1)
            self.early_stopping(val_f1, self.model)
            if self.early_stopping.early_stop:
                logging.info(f'Early stopping triggered at epoch {epoch}')
                self.best_epoch = epoch
                break
        else:
            self.best_epoch = self.max_epochs

        elapsed = str(timedelta(seconds=int(time.time() - t0)))
        logging.info(f'Training finished in {elapsed}. Best epoch: {self.best_epoch}')

        # Load best weights and evaluate on test set
        self._load_best()
        test_loss, test_acc, test_f1 = self._evaluate(self.test_loader)

        logging.info(
            f'Test loss {test_loss:.4f} | Test acc {test_acc:.4f} | Test f1 {test_f1:.4f}'
        )

        return {
            'best_epoch': self.best_epoch,
            'best_val_f1': self.early_stopping.best_score or 0.0,
            'test_acc': test_acc,
            'test_f1': test_f1,
        }

    def _load_best(self) -> None:
        """Restore the best checkpoint from disk."""
        if os.path.exists(self.checkpoint_dir):
            state = torch.load(self.checkpoint_dir, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            logging.info(f'Loaded best checkpoint from {self.checkpoint_dir}')

    # ═══════════════════════════════════════════════════════════════════
    # Core loops
    # ═══════════════════════════════════════════════════════════════════

    def _train_one_epoch(self) -> Tuple[float, float]:
        """Run one training epoch; return ``(avg_loss, accuracy)``."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for i, (images, labels) in tqdm(enumerate(self.train_loader), desc=f"Epoch {self.epoch} Training", total=len(self.train_loader)):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)


        elapsed = time.time() - t0
        avg_loss = total_loss / len(self.train_loader)
        acc = correct / total if total > 0 else 0.0
        logging.info(
            f'  Train epoch {self.epoch} done in {elapsed:.1f}s | '
            f'avg loss {avg_loss:.4f} | acc {acc:.4f}'
        )
        return avg_loss, acc

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> Tuple[float, float, float]:
        """Evaluate on *loader*; return ``(loss, accuracy, macro-F1)``."""
        self.model.eval()
        total_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        n = len(all_labels)
        avg_loss = total_loss / n if n > 0 else 0.0
        acc = sum(1 for p, t in zip(all_preds, all_labels) if p == t) / n if n > 0 else 0.0
        f1 = f1_score(all_labels, all_preds, average='macro') if n > 0 else 0.0
        return avg_loss, acc, f1
