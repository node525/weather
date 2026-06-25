"""Weather classification dataset module.

Leverages lessons from high-throughput tabular pipelines (pre-computed indexes,
stratified split, optimised DataLoader flags) and adapts them to image
classification where the bottleneck is I/O rather than CPU preprocessing.

Directory layout expected::

    datas/row/
    ├── sunny/
    │   ├── sunny_00000.jpg
    │   └── ...
    └── thunder/
        ├── thunder_00000.jpg
        └── ...
"""

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Sequence

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════

class WeatherDataset(Dataset):
    """Map-style dataset for weather image classification.

    All metadata (paths, labels, class names) is pre-computed at construction
    time so that ``__getitem__`` does zero filesystem scanning — only a single
    ``Image.open`` per sample.

    Args:
        samples:  list of ``(path, label)`` pairs — the caller is responsible
                  for splitting before passing this in (see
                  :func:`get_weather_dataloaders`).
        transform: torchvision transform pipeline (pre-built, not per-sample).
    """

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.samples = list(samples)
        self.transform = transform

    # -- core protocol --

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    # -- helpers --

    @property
    def labels(self) -> List[int]:
        """Return the label of every sample (useful for weighted sampling)."""
        return [s[1] for s in self.samples]


# ═══════════════════════════════════════════════════════════════════════
# Transforms
# ═══════════════════════════════════════════════════════════════════════

# ImageNet normalisation used by pretrained torchvision / timm models.
_NORM = {
    'vit':    ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    'resnet': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


_TRAIN_AUG = [
    (transforms.RandomHorizontalFlip, dict(p=0.5)),
    (transforms.RandomRotation, dict(degrees=10)),
    (transforms.ColorJitter, dict(brightness=0.2, contrast=0.2)),
]


def get_transforms(
    model_type: str = 'vit',
    image_size: int = 224,
    is_train: bool = True,
) -> transforms.Compose:
    """Build a transform pipeline for a given pretrained model.

    Args:
        model_type: ``'vit'`` or ``'resnet'`` — selects normalisation stats.
        image_size: target spatial size (square).
        is_train:   if True, include augmentation layers.
    """
    mean, std = _NORM.get(model_type, _NORM['vit'])

    layers = [transforms.Resize((image_size, image_size))]
    if is_train:
        for cls, kwargs in _TRAIN_AUG:
            layers.append(cls(**kwargs))
    layers += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(layers)


# ═══════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════

def get_weather_dataloaders(
    data_dir: str = 'datas/row',
    model_type: str = 'vit',
    image_size: int = 224,
    batch_size: int = 32,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create train / val / test DataLoaders with stratified splits.

    Steps (mirrors the pre-compute-then-reuse pattern from the reference):
    1. Scan ``data_dir`` once → build global ``(path, label)`` list.
    2. 3-way stratified split (train / val / test) preserving per-class ratios.
    3. Build three ``WeatherDataset`` instances, each with its own sample slice.
    4. Wrap in ``DataLoader`` with ``persistent_workers`` + ``prefetch_factor``
       + ``pin_memory`` to keep GPU fed.

    Args:
        data_dir:   root directory containing class subdirectories.
        model_type: ``'vit'`` or ``'resnet'``.
        image_size: target square image size.
        batch_size: per-GPU batch size.
        val_ratio:  fraction of total data reserved for validation.
        test_ratio: fraction of total data reserved for test.
        num_workers: DataLoader worker processes.
        seed:        random seed for reproducibility.

    Returns:
        ``(train_loader, val_loader, test_loader, classes)`` — ``classes`` is
        the sorted list of class names (index = label id).
    """
    random.seed(seed)

    root = Path(data_dir)

    # ---- 1. Scan once: build (path, label) list + class mapping ----
    class_dirs = sorted(d for d in root.iterdir()
                        if d.is_dir() and not d.name.startswith('.'))
    classes = [d.name for d in class_dirs]
    class_to_idx = {name: i for i, name in enumerate(classes)}

    samples: List[Tuple[Path, int]] = []
    for d in class_dirs:
        label = class_to_idx[d.name]
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
            samples.extend((p, label) for p in d.glob(ext))

    if not samples:
        raise FileNotFoundError(f'No images found under {root}')

    # ---- 2. 3-way stratified split ----
    class_buckets: Dict[int, List[int]] = {}
    for idx, (_, label) in enumerate(samples):
        class_buckets.setdefault(label, []).append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for label, bucket in class_buckets.items():
        random.shuffle(bucket)
        n_total = len(bucket)
        n_test = max(1, int(n_total * test_ratio))
        n_val = max(1, int(n_total * val_ratio))
        test_idx.extend(bucket[:n_test])
        val_idx.extend(bucket[n_test:n_test + n_val])
        train_idx.extend(bucket[n_test + n_val:])

    random.shuffle(train_idx)

    # ---- 3. Build datasets (each gets its own sample slice) ----
    train_ds = WeatherDataset(
        samples=[samples[i] for i in train_idx],
        transform=get_transforms(model_type, image_size, is_train=True),
    )
    val_ds = WeatherDataset(
        samples=[samples[i] for i in val_idx],
        transform=get_transforms(model_type, image_size, is_train=False),
    )
    test_ds = WeatherDataset(
        samples=[samples[i] for i in test_idx],
        transform=get_transforms(model_type, image_size, is_train=False),
    )

    # ---- 4. Optimised DataLoaders ----
    use_cuda = torch.cuda.is_available()

    _train_kw: dict = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = 2

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=min(2, num_workers), pin_memory=use_cuda,
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=min(2, num_workers), pin_memory=use_cuda,
    )

    return train_loader, val_loader, test_loader, classes
