from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets as tv_datasets
from torchvision import transforms

DatasetFormat = Literal["auto", "imagefolder", "mlodawski"]


class RemappedImageFolder(Dataset):
    """
    Explicitly maps:
      closed -> 1.0
      open   -> 0.0

    This avoids ImageFolder's alphabetical class ordering issue.
    """

    def __init__(
        self,
        root: Path,
        transform: transforms.Compose,
        open_class: str = "open",
        closed_class: str = "closed",
    ):
        self.base = tv_datasets.ImageFolder(root, transform=transform)
        classes = self.base.classes

        if open_class not in classes or closed_class not in classes:
            raise ValueError(
                f"Expected class folders '{open_class}' and '{closed_class}' under {root}. "
                f"Found: {classes}"
            )

        self.open_idx = classes.index(open_class)
        self.closed_idx = classes.index(closed_class)
        self.targets01 = [
            1 if y == self.closed_idx else 0 for _, y in self.base.samples
        ]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, y = self.base[idx]
        y01 = 1.0 if y == self.closed_idx else 0.0
        return img, torch.tensor(y01, dtype=torch.float32)


class MlodawskiEyesDataset(Dataset):
    """
    Wraps MichalMlodawski/closed-open-eyes parquet rows as individual eye crops.

    Each source row contains a full face image, left/right eye boxes, and one
    open/closed label. The classifier consumes 64x64 eye crops, so each row
    becomes two examples: left eye and right eye.
    """

    _BOX_COLUMNS = {
        "left": "Left_eye_react",
        "right": "Right_eye_react",
    }

    def __init__(
        self,
        hf_dataset: Any,
        transform: transforms.Compose,
        open_label: str = "open_eyes",
        closed_label: str = "closed_eyes",
        eyes: tuple[str, ...] = ("left", "right"),
        crop_scale: float = 2.4,
        min_crop_size: int = 32,
    ):
        unknown_eyes = set(eyes) - set(self._BOX_COLUMNS)
        if unknown_eyes:
            raise ValueError(f"Unknown eye side(s): {sorted(unknown_eyes)}")

        self.base = hf_dataset
        self.transform = transform
        self.open_label = open_label
        self.closed_label = closed_label
        self.eyes = eyes
        self.crop_scale = crop_scale
        self.min_crop_size = min_crop_size

        self._row_targets = [
            self._label_to_target(label) for label in self.base["Label"]
        ]
        self.targets01 = [
            target for target in self._row_targets for _ in range(len(self.eyes))
        ]

    def __len__(self) -> int:
        return len(self.base) * len(self.eyes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_idx, eye_idx = divmod(idx, len(self.eyes))
        eye = self.eyes[eye_idx]
        row = self.base[int(row_idx)]

        image = self._decode_image(row["Image_data"])
        box = row[self._BOX_COLUMNS[eye]]
        image = self._crop_eye(image, box)

        if self.transform is not None:
            image = self.transform(image)

        target = torch.tensor(self._row_targets[row_idx], dtype=torch.float32)
        return image, target

    def _label_to_target(self, label: str) -> int:
        if label == self.closed_label:
            return 1
        if label == self.open_label:
            return 0
        raise ValueError(
            f"Unexpected label {label!r}; expected {self.open_label!r} or "
            f"{self.closed_label!r}"
        )

    def _decode_image(self, image_data: Any) -> Image.Image:
        file_obj = image_data["file"] if isinstance(image_data, dict) else image_data

        if isinstance(file_obj, Image.Image):
            return file_obj.convert("RGB")
        if isinstance(file_obj, bytes):
            return Image.open(io.BytesIO(file_obj)).convert("RGB")
        if isinstance(file_obj, dict):
            if isinstance(file_obj.get("bytes"), bytes):
                return Image.open(io.BytesIO(file_obj["bytes"])).convert("RGB")
            if file_obj.get("path"):
                return Image.open(file_obj["path"]).convert("RGB")

        raise TypeError(f"Unsupported Image_data.file type: {type(file_obj)!r}")

    def _crop_eye(self, image: Image.Image, box: list[int] | tuple[int, ...]) -> Image.Image:
        if len(box) != 4:
            return image

        x, y, w, h = [float(v) for v in box]
        if w <= 0 or h <= 0:
            return image

        cx = x + w / 2.0
        cy = y + h / 2.0
        crop_size = max(w, h, float(self.min_crop_size)) * self.crop_scale

        left = max(0, round(cx - crop_size / 2.0))
        top = max(0, round(cy - crop_size / 2.0))
        right = min(image.width, round(cx + crop_size / 2.0))
        bottom = min(image.height, round(cy + crop_size / 2.0))

        if right <= left or bottom <= top:
            return image

        return image.crop((left, top, right, bottom))


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader | None
    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset | None
    dataset_format: str


def train_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=8,
                translate=(0.05, 0.05),
                scale=(0.90, 1.10),
                shear=(-3, 3),
            ),
            transforms.ColorJitter(brightness=0.35, contrast=0.35),
            transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, 1.2))],
                p=0.25,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
            transforms.RandomErasing(
                p=0.20,
                scale=(0.02, 0.08),
                ratio=(0.3, 3.3),
                value=0.0,
            ),
        ]
    )


def eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def create_dataloaders(
    data_root: str | Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    dataset_format: DatasetFormat = "auto",
    balanced_sampler: bool = True,
    val_fraction: float = 0.10,
    test_fraction: float = 0.0,
    seed: int = 1337,
    imagefolder_open_class: str = "open",
    imagefolder_closed_class: str = "closed",
    mlodawski_open_label: str = "open_eyes",
    mlodawski_closed_label: str = "closed_eyes",
    mlodawski_crop_scale: float = 2.4,
    pin_memory: bool = False,
) -> DataLoaders:
    root = Path(data_root)
    resolved_format = _resolve_dataset_format(root, dataset_format)

    if resolved_format == "imagefolder":
        train_ds, val_ds, test_ds = _create_imagefolder_datasets(
            root=root,
            img_size=img_size,
            open_class=imagefolder_open_class,
            closed_class=imagefolder_closed_class,
        )
    elif resolved_format == "mlodawski":
        train_ds, val_ds, test_ds = _create_mlodawski_datasets(
            root=root,
            img_size=img_size,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
            open_label=mlodawski_open_label,
            closed_label=mlodawski_closed_label,
            crop_scale=mlodawski_crop_scale,
        )
    else:
        raise ValueError(f"Unsupported dataset format: {resolved_format}")

    sampler = _balanced_sampler(train_ds) if balanced_sampler else None
    train_loader = _make_loader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=sampler is None,
        sampler=sampler,
        pin_memory=pin_memory,
    )
    val_loader = _make_loader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        sampler=None,
        pin_memory=pin_memory,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = _make_loader(
            test_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            sampler=None,
            pin_memory=pin_memory,
        )

    return DataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        dataset_format=resolved_format,
    )


def _create_imagefolder_datasets(
    root: Path,
    img_size: int,
    open_class: str,
    closed_class: str,
) -> tuple[Dataset, Dataset, Dataset | None]:
    train_ds = RemappedImageFolder(
        root / "train",
        train_transform(img_size),
        open_class=open_class,
        closed_class=closed_class,
    )
    val_ds = RemappedImageFolder(
        root / "val",
        eval_transform(img_size),
        open_class=open_class,
        closed_class=closed_class,
    )

    test_dir = root / "test"
    test_ds = None
    if test_dir.exists():
        test_ds = RemappedImageFolder(
            test_dir,
            eval_transform(img_size),
            open_class=open_class,
            closed_class=closed_class,
        )

    return train_ds, val_ds, test_ds


def _create_mlodawski_datasets(
    root: Path,
    img_size: int,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    open_label: str,
    closed_label: str,
    crop_scale: float,
) -> tuple[Dataset, Dataset, Dataset | None]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be greater than 0 and less than 1")
    if test_fraction < 0.0:
        raise ValueError("test_fraction must be non-negative")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be less than 1")

    from datasets import load_dataset

    parquet_files = _mlodawski_parquet_files(root)
    base = load_dataset(
        "parquet",
        data_files=[str(path) for path in parquet_files],
        split="train",
    )

    holdout_fraction = val_fraction + test_fraction
    split = base.train_test_split(
        test_size=holdout_fraction,
        seed=seed,
        shuffle=True,
    )
    train_base = split["train"]
    holdout = split["test"]

    test_base = None
    if test_fraction > 0.0:
        relative_test_fraction = test_fraction / holdout_fraction
        holdout_split = holdout.train_test_split(
            test_size=relative_test_fraction,
            seed=seed,
            shuffle=True,
        )
        val_base = holdout_split["train"]
        test_base = holdout_split["test"]
    else:
        val_base = holdout

    train_ds = MlodawskiEyesDataset(
        train_base,
        train_transform(img_size),
        open_label=open_label,
        closed_label=closed_label,
        crop_scale=crop_scale,
    )
    val_ds = MlodawskiEyesDataset(
        val_base,
        eval_transform(img_size),
        open_label=open_label,
        closed_label=closed_label,
        crop_scale=crop_scale,
    )
    test_ds = None
    if test_base is not None:
        test_ds = MlodawskiEyesDataset(
            test_base,
            eval_transform(img_size),
            open_label=open_label,
            closed_label=closed_label,
            crop_scale=crop_scale,
        )

    return train_ds, val_ds, test_ds


def _mlodawski_parquet_files(root: Path) -> list[Path]:
    candidates = sorted((root / "data").glob("dataset_*.parquet"))
    if not candidates:
        candidates = sorted(root.glob("dataset_*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"Expected parquet shards at {root / 'data'}/dataset_*.parquet "
            f"or {root}/dataset_*.parquet"
        )
    return candidates


def _resolve_dataset_format(root: Path, dataset_format: DatasetFormat) -> str:
    if dataset_format != "auto":
        return dataset_format
    if (root / "data").exists() and list((root / "data").glob("dataset_*.parquet")):
        return "mlodawski"
    if (root / "train").exists() and (root / "val").exists():
        return "imagefolder"
    raise ValueError(
        f"Could not infer dataset format from {root}. Expected either "
        "data/dataset_*.parquet or train/ and val/ ImageFolder directories."
    )


def _balanced_sampler(dataset: Dataset) -> WeightedRandomSampler:
    targets = getattr(dataset, "targets01", None)
    if targets is None:
        raise ValueError("balanced_sampler requires dataset.targets01")

    targets_t = torch.tensor(targets, dtype=torch.long)
    counts = torch.bincount(targets_t, minlength=2).float()
    weights_per_class = 1.0 / counts.clamp_min(1)
    weights = weights_per_class[targets_t]

    return WeightedRandomSampler(
        weights=weights.double(),
        num_samples=len(weights),
        replacement=True,
    )


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    sampler: WeightedRandomSampler | None,
    pin_memory: bool,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)
