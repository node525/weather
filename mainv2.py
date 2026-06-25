"""Entry point for weather classification training.

Usage::

    python main.py                              # all defaults
    python main.py --batch_size 64 --lr 1e-4   # custom hyperparams
"""

import warnings
warnings.filterwarnings("ignore")
import argparse
import logging
import os

import torch
from torch.utils.tensorboard import SummaryWriter

from utils.others import create_logger, set_seed
from utils.weather_dataset import get_weather_dataloaders
from model.modelv2 import WeatherBaseline
from utils.train import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Weather Classification — Baseline')

    # ---- Data ----
    p.add_argument('--data_dir', default='datas/row/train')
    p.add_argument('--model_type', default='vit', choices=['vit', 'resnet'])
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--val_ratio', type=float, default=0.15)
    p.add_argument('--test_ratio', type=float, default=0.15)
    p.add_argument('--num_workers', type=int, default=4)

    # ---- Model ----
    p.add_argument('--vit_path', default='datas/clip-vit-base-patch16')
    p.add_argument('--lstm_hidden', type=int, default=256)
    p.add_argument('--lstm_layers', type=int, default=2)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--d_ff', type=int, default=1024)
    p.add_argument('--n_tf_layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.3)

    # ---- LoRA ----
    p.add_argument('--use_lora', type=bool, default=True,
                   help='Enable LoRA fine-tuning of ViT attention layers')
    p.add_argument('--lora_r', type=int, default=8,
                   help='LoRA rank (default 8)')
    p.add_argument('--lora_alpha', type=int, default=16,
                   help='LoRA alpha scaling factor (default 16)')
    p.add_argument('--lora_dropout', type=float, default=0.1,
                   help='Dropout on LoRA input (default 0.1)')

    # ---- Training ----
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--max_epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--log_interval', type=int, default=20)

    # ---- Output ----
    p.add_argument('--log_dir', default='datas/logs')
    p.add_argument('--checkpoint_dir', default='datas/checkpoints/best_modelv2_v1.pth')
    p.add_argument('--tf_events_dir', default='datas/logs/tensorboard')
    p.add_argument('--seed', type=int, default=42)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    # ---- Logging ----
    os.makedirs(args.log_dir, exist_ok=True)
    create_logger(os.path.join(args.log_dir, 'train_vit.log'))
    logging.info('=' * 60)
    logging.info(f'Args: {vars(args)}')
    logging.info('=' * 60)

    # ---- TensorBoard ----
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data ----
    train_loader, val_loader, test_loader, classes = get_weather_dataloaders(
        data_dir=args.data_dir,
        model_type=args.model_type,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    logging.info(f'Classes ({len(classes)}): {classes}')
    logging.info(
        f'Split sizes — train: {len(train_loader.dataset)}, '
        f'val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}'
    )

    # ---- Model ----
    model = WeatherBaseline(
        vit_path=args.vit_path,
        num_classes=len(classes),
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_tf_layers=args.n_tf_layers,
        dropout=args.dropout,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logging.info(f'Model params: {total/1e6:.1f}M total, {trainable/1e6:.1f}M trainable')

    # ---- Train ----
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        writer=writer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        max_epochs=args.max_epochs,
        log_interval=args.log_interval,
    )

    result = trainer.train()

    # ---- Report ----
    logging.info('=' * 60)
    logging.info(f'Best epoch:    {result["best_epoch"]}')
    logging.info(f'Best val F1:   {result.get("best_val_f1", 0):.4f}')
    logging.info(f'Test accuracy: {result["test_acc"]:.4f}')
    logging.info(f'Test F1:       {result["test_f1"]:.4f}')
    logging.info('=' * 60)
    logging.info('Training complete!')

    writer.close()


if __name__ == '__main__':
    main()
