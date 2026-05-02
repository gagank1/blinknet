from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets as tv_datasets
from torchvision import transforms


class RemappedImageFolder(Dataset):
    """ImageFolder with stable targets: closed -> 1.0, open -> 0.0."""

    def __init__(
        self,
        root: Path,
        transform: transforms.Compose,
        open_class: str = "open",
        closed_class: str = "closed",
    ):
        self.base = tv_datasets.ImageFolder(root, transform=transform)
        self.closed_idx = self.base.classes.index(closed_class)
        self.open_idx = self.base.classes.index(open_class)
        self.target_by_idx = {self.open_idx: 0, self.closed_idx: 1}
        self.targets01 = [
            self.target_by_idx[y] for _, y in self.base.samples
        ]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, y = self.base[idx]
        return img, torch.tensor(float(self.target_by_idx[y]), dtype=torch.float32)


class MlodawskiEyesDataset(Dataset):
    """Parquet face rows as left/right eye crops."""

    box_columns = ("Left_eye_react", "Right_eye_react")

    def __init__(
        self,
        hf_dataset,
        transform: transforms.Compose,
        open_label: str = "open_eyes",
        closed_label: str = "closed_eyes",
        crop_scale: float = 2.4,
        min_crop_size: int = 32,
    ):
        self.base = hf_dataset
        self.transform = transform
        self.crop_scale = crop_scale
        self.min_crop_size = min_crop_size
        self.target_by_label = {open_label: 0, closed_label: 1}
        self.row_targets = [
            self.target_by_label[label] for label in self.base["Label"]
        ]
        self.targets01 = [
            target for target in self.row_targets for _ in self.box_columns
        ]

    def __len__(self) -> int:
        return len(self.base) * len(self.box_columns)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_idx, eye_idx = divmod(idx, len(self.box_columns))
        row = self.base[int(row_idx)]

        image = Image.open(io.BytesIO(row["Image_data"]["file"])).convert("RGB")
        image = self.crop_eye(image, row[self.box_columns[eye_idx]])

        return (
            self.transform(image),
            torch.tensor(float(self.row_targets[row_idx]), dtype=torch.float32),
        )

    def crop_eye(self, image: Image.Image, box: list[int]) -> Image.Image:
        x, y, w, h = [float(v) for v in box]
        cx = x + w / 2.0
        cy = y + h / 2.0
        size = max(w, h, float(self.min_crop_size)) * self.crop_scale

        left = max(0, round(cx - size / 2.0))
        top = max(0, round(cy - size / 2.0))
        right = min(image.width, round(cx + size / 2.0))
        bottom = min(image.height, round(cy + size / 2.0))
        return image.crop((left, top, right, bottom))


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
    dataset_format: str = "auto",
    balanced_sampler: bool = True,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int = 1337,
    imagefolder_open_class: str = "open",
    imagefolder_closed_class: str = "closed",
    mlodawski_open_label: str = "open_eyes",
    mlodawski_closed_label: str = "closed_eyes",
    mlodawski_crop_scale: float = 2.4,
    pin_memory: bool = False,
):
    root = Path(data_root)
    train_tf = train_transform(img_size)
    eval_tf = eval_transform(img_size)

    parquet_files = sorted((root / "data").glob("dataset_*.parquet"))
    if dataset_format == "auto":
        dataset_format = "mlodawski" if parquet_files else "imagefolder"

    if dataset_format == "imagefolder":
        train_ds = RemappedImageFolder(
            root / "train",
            train_tf,
            open_class=imagefolder_open_class,
            closed_class=imagefolder_closed_class,
        )
        val_ds = RemappedImageFolder(
            root / "val",
            eval_tf,
            open_class=imagefolder_open_class,
            closed_class=imagefolder_closed_class,
        )
        test_dir = root / "test"
        test_ds = (
            RemappedImageFolder(
                test_dir,
                eval_tf,
                open_class=imagefolder_open_class,
                closed_class=imagefolder_closed_class,
            )
            if test_dir.exists()
            else None
        )
    else:
        from datasets import load_dataset

        if not parquet_files:
            parquet_files = sorted(root.glob("dataset_*.parquet"))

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
        if test_fraction > 0:
            holdout = holdout.train_test_split(
                test_size=test_fraction / holdout_fraction,
                seed=seed,
                shuffle=True,
            )
            val_base = holdout["train"]
            test_base = holdout["test"]
        else:
            val_base = holdout

        train_ds = MlodawskiEyesDataset(
            train_base,
            train_tf,
            open_label=mlodawski_open_label,
            closed_label=mlodawski_closed_label,
            crop_scale=mlodawski_crop_scale,
        )
        val_ds = MlodawskiEyesDataset(
            val_base,
            eval_tf,
            open_label=mlodawski_open_label,
            closed_label=mlodawski_closed_label,
            crop_scale=mlodawski_crop_scale,
        )
        test_ds = (
            MlodawskiEyesDataset(
                test_base,
                eval_tf,
                open_label=mlodawski_open_label,
                closed_label=mlodawski_closed_label,
                crop_scale=mlodawski_crop_scale,
            )
            if test_base is not None
            else None
        )

    sampler = None
    if balanced_sampler:
        targets = torch.tensor(train_ds.targets01, dtype=torch.long)
        counts = torch.bincount(targets, minlength=2).float()
        weights = (1.0 / counts.clamp_min(1))[targets]
        sampler = WeightedRandomSampler(
            weights=weights.double(),
            num_samples=len(weights),
            replacement=True,
        )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    return SimpleNamespace(
        train=DataLoader(
            train_ds,
            shuffle=sampler is None,
            sampler=sampler,
            **loader_kwargs,
        ),
        val=DataLoader(val_ds, shuffle=False, **loader_kwargs),
        test=DataLoader(test_ds, shuffle=False, **loader_kwargs)
        if test_ds is not None
        else None,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        dataset_format=dataset_format,
    )
