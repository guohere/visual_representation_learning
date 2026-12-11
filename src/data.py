"""Dataset loaders and deterministic split utilities.

Supports:
1. Imagenette (via torchvision.datasets.Imagenette) - 10 ImageNet classes for
   multi-class probing, leave-one-class-in anomaly detection, and robustness.
2. MVTec-AD (or any industrial folder with train/good and test/{good,defect}) -
   one-class industrial anomaly detection and robustness.
3. Synthetic geometric benchmark - instant offline verification and unit testing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

from src.corruptions import apply_corruption

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    """Single dataset sample pointing to an image file on disk."""

    path: str
    label: int
    class_name: str
    is_anomaly: int = 0  # Used explicitly for one-class datasets like MVTec-AD


@dataclass
class DatasetBundle:
    """Deterministic train/val splits shared identically across all backbones."""

    name: str
    task_type: str  # "multiclass" or "one_class"
    class_names: List[str]
    train: List[ImageRecord]
    val: List[ImageRecord]

    @property
    def split_signature(self) -> str:
        """Short deterministic hash identifying the exact split composition."""
        h = hashlib.sha256()
        h.update(f"{self.name}|{self.task_type}|{len(self.train)}|{len(self.val)}".encode())
        for rec in self.train[:20] + self.val[:20]:
            h.update(f"{Path(rec.path).name}:{rec.label}:{rec.is_anomaly}".encode())
        return h.hexdigest()[:12]


class ImageListDataset(Dataset):
    """PyTorch Dataset backed by a list of ImageRecords with optional corruption."""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        corruption: str = "clean",
        severity: int = 2,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.corruption = corruption
        self.severity = severity
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor | Image.Image, int]:
        rec = self.records[idx]
        with Image.open(rec.path) as img:
            rgb = img.convert("RGB")
        if self.corruption != "clean":
            rgb = apply_corruption(
                rgb,
                corruption=self.corruption,
                severity=self.severity,
                seed=self.seed + idx,
            )
        if self.transform is not None:
            return self.transform(rgb), rec.label
        return rgb, rec.label


def _stratified_subsample(
    records: Sequence[ImageRecord],
    max_per_class: Optional[int],
    seed: int,
) -> List[ImageRecord]:
    """Deterministically cap samples per class while keeping class order."""
    if max_per_class is None or max_per_class <= 0:
        return list(records)

    rng = np.random.default_rng(seed)
    by_label: dict[int, List[ImageRecord]] = {}
    for rec in records:
        by_label.setdefault(rec.label, []).append(rec)

    selected: List[ImageRecord] = []
    for label in sorted(by_label.keys()):
        group = sorted(by_label[label], key=lambda r: r.path)
        if len(group) > max_per_class:
            indices = rng.choice(len(group), size=max_per_class, replace=False)
            indices.sort()
            group = [group[i] for i in indices]
        selected.extend(group)
    return selected


def load_imagenette(
    data_dir: Path,
    size: str = "160px",
    max_train_per_class: Optional[int] = 100,
    max_val_per_class: Optional[int] = 50,
    seed: int = 42,
    download: bool = True,
) -> DatasetBundle:
    """Load Imagenette via torchvision with deterministic stratified subsampling.

    Defaults to 100 train / 50 val images per class (1,000 train / 500 val total),
    which runs fast even on CPU while preserving all 10 classes. Pass None for
    full dataset (~9,469 train / 3,925 val).
    """
    from torchvision.datasets import Imagenette

    root = Path(data_dir) / "imagenette"
    root.mkdir(parents=True, exist_ok=True)

    train_folder = root / f"imagenette2-{size.replace('px', '')}" if size != "full" else root / "imagenette2"
    need_download = download and not train_folder.exists()

    train_ds = Imagenette(root=str(root), split="train", size=size, download=need_download)
    val_ds = Imagenette(root=str(root), split="val", size=size, download=False)

    # torchvision Imagenette stores class tuples like ('tench', 'Tinca tinca')
    class_names = [c[0] if isinstance(c, (tuple, list)) else str(c) for c in train_ds.classes]

    train_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for path, label in train_ds._samples
    ]
    val_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for path, label in val_ds._samples
    ]

    train_records = _stratified_subsample(train_records, max_train_per_class, seed=seed)
    val_records = _stratified_subsample(val_records, max_val_per_class, seed=seed + 1)

    return DatasetBundle(
        name=f"imagenette_{size}",
        task_type="multiclass",
        class_names=class_names,
        train=train_records,
        val=val_records,
    )


def load_fgvc_aircraft(
    data_dir: Path,
    annotation_level: str = "variant",
    max_train_per_class: Optional[int] = None,
    max_val_per_class: Optional[int] = None,
    seed: int = 42,
    download: bool = True,
) -> DatasetBundle:
    """Load FGVC-Aircraft (fine-grained recognition: 100 variants / 70 families / 30 manufacturers).

    Uses the official 'trainval' (6,667 images) and 'test' (3,333 images) splits
    with optional deterministic stratified subsampling.
    """
    from torchvision.datasets import FGVCAircraft

    root = Path(data_dir) / "fgvc_aircraft"
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / "fgvc-aircraft-2013b"
    need_download = download and not extracted.exists()

    train_ds = FGVCAircraft(
        root=str(root),
        split="trainval",
        annotation_level=annotation_level,
        download=need_download,
    )
    val_ds = FGVCAircraft(
        root=str(root),
        split="test",
        annotation_level=annotation_level,
        download=False,
    )

    class_names = list(train_ds.classes)
    train_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for path, label in zip(train_ds._image_files, train_ds._labels)
    ]
    val_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for path, label in zip(val_ds._image_files, val_ds._labels)
    ]

    train_records = _stratified_subsample(train_records, max_train_per_class, seed=seed)
    val_records = _stratified_subsample(val_records, max_val_per_class, seed=seed + 1)

    return DatasetBundle(
        name=f"fgvc_aircraft_{annotation_level}",
        task_type="multiclass",
        class_names=class_names,
        train=train_records,
        val=val_records,
    )


def load_dtd(
    data_dir: Path,
    partition: int = 1,
    max_train_per_class: Optional[int] = None,
    max_val_per_class: Optional[int] = None,
    seed: int = 42,
    download: bool = True,
) -> DatasetBundle:
    """Load Describable Textures Dataset (DTD, 47 texture classes).

    Combines official train + val splits (80 images/class = 3,760 train) and
    evaluates on the official test split (40 images/class = 1,880 test).
    """
    from torchvision.datasets import DTD

    root = Path(data_dir) / "dtd"
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / "dtd" / "dtd"
    need_download = download and not extracted.exists()

    tr_ds = DTD(root=str(root), split="train", partition=partition, download=need_download)
    va_ds = DTD(root=str(root), split="val", partition=partition, download=False)
    te_ds = DTD(root=str(root), split="test", partition=partition, download=False)

    class_names = list(tr_ds.classes)
    train_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for ds in (tr_ds, va_ds)
        for path, label in zip(ds._image_files, ds._labels)
    ]
    val_records = [
        ImageRecord(path=str(path), label=int(label), class_name=class_names[int(label)])
        for path, label in zip(te_ds._image_files, te_ds._labels)
    ]

    train_records = _stratified_subsample(train_records, max_train_per_class, seed=seed)
    val_records = _stratified_subsample(val_records, max_val_per_class, seed=seed + 1)

    return DatasetBundle(
        name=f"dtd_p{partition}",
        task_type="multiclass",
        class_names=class_names,
        train=train_records,
        val=val_records,
    )


def ensure_mvtec_categories(
    mvtec_root: Path,
    categories: Sequence[str],
) -> Path:
    """Ensure requested MVTec-AD categories exist under mvtec_root, downloading if needed.

    Checks local disk first. If any requested category is missing, attempts public
    Hugging Face mirrors cleanly (streaming/extracting only requested categories
    when reading from an archive).
    """
    mvtec_root = Path(mvtec_root)
    mvtec_root.mkdir(parents=True, exist_ok=True)

    missing = [
        c for c in categories
        if not ((mvtec_root / c / "train" / "good").exists() and (mvtec_root / c / "test").exists())
    ]
    if not missing:
        return mvtec_root

    errors: List[str] = []

    # Strategy 1: Public HF dataset mirrors with individual category tar.xz or monolithic archive
    try:
        import tarfile
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        candidate_repos = [
            "micguida1/mvtech_anomaly_detection",
            "tengdazhang/mvtec-ad",
            "anomalib/mvtec-ad",
        ]
        # Also discover top public HF repos mentioning mvtec if needed
        for repo_id in candidate_repos:
            try:
                files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            except Exception as exc:
                errors.append(f"{repo_id}: {exc}")
                continue

            # Case 1a: Individual <category>.tar.xz archives (fast, small)
            per_cat = {c: next((f for f in files if f.endswith(f"{c}.tar.xz")), None) for c in missing}
            if all(per_cat.values()):
                for cat, fname in per_cat.items():
                    print(f"[MVTec-AD] Downloading {cat} from {repo_id}/{fname} ...")
                    archive = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
                    with tarfile.open(archive, "r:xz") as tf:
                        tf.extractall(path=mvtec_root)
                return mvtec_root

            # Case 1b: Single mvtec_anomaly_detection.tar.xz archive (extract only requested categories)
            mono = next((f for f in files if f.endswith("mvtec_anomaly_detection.tar.xz")), None)
            if mono is not None:
                print(f"[MVTec-AD] Downloading archive from {repo_id}/{mono} ...")
                archive = hf_hub_download(repo_id=repo_id, filename=mono, repo_type="dataset")
                prefixes = tuple(f"{c}/" for c in missing) + tuple(f"./{c}/" for c in missing)
                print(f"[MVTec-AD] Extracting categories {missing} ...")
                with tarfile.open(archive, "r:xz") as tf:
                    members = [
                        m for m in tf.getmembers()
                        if m.name.startswith(prefixes) and "ground_truth/" not in m.name
                    ]
                    tf.extractall(path=mvtec_root, members=members)
                still_missing = [
                    c for c in missing
                    if not (mvtec_root / c / "train" / "good").exists()
                ]
                if not still_missing:
                    return mvtec_root
    except Exception as exc:
        errors.append(f"hf_hub_tar: {exc}")

    # Strategy 2: Hugging Face `datasets` parquet mirror (e.g. foersben/mvtec-ad or Voxel51/mvtec-ad)
    try:
        from datasets import load_dataset

        for hf_repo in ("foersben/mvtec-ad", "Voxel51/mvtec-ad", "BrachioLab/mvtec-ad"):
            try:
                ds_dict = load_dataset(hf_repo)
                print(f"[MVTec-AD] Exporting categories {missing} from HF dataset '{hf_repo}' ...")
                wanted = set(missing)
                counters: dict[tuple[str, str, str], int] = {}
                for split_name, ds in ds_dict.items():
                    cols = set(ds.column_names)
                    cat_col = next((c for c in ("category", "object", "class", "subset") if c in cols), None)
                    img_col = next((c for c in ("image", "img") if c in cols), None)
                    def_col = next((c for c in ("defect", "defect_type", "label", "anomaly_type") if c in cols), None)
                    if not (cat_col and img_col):
                        continue
                    is_train_split = "train" in split_name.lower()
                    for row in ds:
                        cat = str(row[cat_col]).strip().lower()
                        if cat not in wanted:
                            continue
                        raw_def = row[def_col] if def_col else "good"
                        if isinstance(raw_def, int):
                            defect_name = "good" if raw_def == 0 else f"defect_{raw_def}"
                        else:
                            defect_name = str(raw_def).strip().lower() or "good"
                        sub_split = "train" if (is_train_split and defect_name == "good") else "test"
                        out_dir = mvtec_root / cat / sub_split / defect_name
                        out_dir.mkdir(parents=True, exist_ok=True)
                        key = (cat, sub_split, defect_name)
                        idx = counters.get(key, 0)
                        counters[key] = idx + 1
                        img = row[img_col]
                        if isinstance(img, Image.Image):
                            img.convert("RGB").save(out_dir / f"{idx:04d}.png")
                still_missing = [
                    c for c in missing
                    if not ((mvtec_root / c / "train" / "good").exists() and (mvtec_root / c / "test").exists())
                ]
                if not still_missing:
                    return mvtec_root
            except Exception as exc:
                errors.append(f"{hf_repo}: {exc}")
    except Exception as exc:
        errors.append(f"hf_datasets: {exc}")

    raise RuntimeError(
        f"Could not automatically download MVTec-AD categories {missing} into '{mvtec_root}'. "
        f"Tried sources with errors: {errors}"
    )


def load_mvtec_ad(
    mvtec_root: Path,
    category: str = "bottle",
    max_train: Optional[int] = None,
    seed: int = 42,
) -> DatasetBundle:
    """Load an MVTec-AD category (or any folder following train/good + test/{good,defect})."""
    cat_dir = Path(mvtec_root) / category
    train_good_dir = cat_dir / "train" / "good"
    test_dir = cat_dir / "test"

    if not train_good_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected MVTec-AD structure at '{cat_dir}' with 'train/good' and 'test/'."
        )

    def _list_images(folder: Path) -> List[Path]:
        return sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    train_records = [
        ImageRecord(path=str(p), label=0, class_name="good", is_anomaly=0)
        for p in _list_images(train_good_dir)
    ]
    if max_train is not None and len(train_records) > max_train:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(train_records), size=max_train, replace=False))
        train_records = [train_records[i] for i in idx]

    defect_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir())
    class_names = ["good"] + [d.name for d in defect_dirs if d.name != "good"]
    name_to_label = {name: i for i, name in enumerate(class_names)}

    val_records: List[ImageRecord] = []
    for sub in defect_dirs:
        is_anom = 0 if sub.name == "good" else 1
        lbl = name_to_label[sub.name]
        for p in _list_images(sub):
            val_records.append(
                ImageRecord(path=str(p), label=lbl, class_name=sub.name, is_anomaly=is_anom)
            )

    return DatasetBundle(
        name=f"mvtec_{category}",
        task_type="one_class",
        class_names=class_names,
        train=train_records,
        val=val_records,
    )


def load_synthetic(
    data_dir: Path,
    train_per_class: int = 24,
    val_per_class: int = 12,
    image_size: int = 160,
    seed: int = 42,
) -> DatasetBundle:
    """Create a deterministic synthetic 5-class RGB dataset for offline verification.

    Each class has a distinct geometric shape + color family + background texture,
    making it quick to generate locally while exercising the exact same I/O and
    representation pipeline as Imagenette.
    """
    classes = [
        ("red_circle", (215, 55, 55), "circle"),
        ("blue_square", (50, 105, 220), "square"),
        ("green_triangle", (45, 175, 85), "triangle"),
        ("gold_diamond", (225, 175, 40), "diamond"),
        ("purple_cross", (150, 65, 200), "cross"),
    ]
    root = Path(data_dir) / "synthetic_shapes"
    rng = np.random.default_rng(seed)

    def _build_split(split: str, count_per_class: int) -> List[ImageRecord]:
        records: List[ImageRecord] = []
        for label, (cname, base_rgb, shape) in enumerate(classes):
            out_dir = root / split / cname
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count_per_class):
                fpath = out_dir / f"{cname}_{idx:03d}.png"
                if not fpath.exists():
                    bg = rng.integers(210, 245, size=(image_size, image_size, 3), dtype=np.uint8)
                    img = Image.fromarray(bg, mode="RGB")
                    draw = ImageDraw.Draw(img)

                    jitter = rng.integers(-22, 23, size=3)
                    color = tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(base_rgb, jitter))

                    cx = int(rng.integers(image_size // 3, 2 * image_size // 3))
                    cy = int(rng.integers(image_size // 3, 2 * image_size // 3))
                    r = int(rng.integers(image_size // 6, image_size // 4))

                    if shape == "circle":
                        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
                    elif shape == "square":
                        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color)
                    elif shape == "triangle":
                        pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
                        draw.polygon(pts, fill=color)
                    elif shape == "diamond":
                        pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
                        draw.polygon(pts, fill=color)
                    elif shape == "cross":
                        t = max(6, r // 3)
                        draw.rectangle((cx - t, cy - r, cx + t, cy + r), fill=color)
                        draw.rectangle((cx - r, cy - t, cx + r, cy + t), fill=color)

                    img.save(fpath)
                records.append(ImageRecord(path=str(fpath), label=label, class_name=cname))
        return records

    train_records = _build_split("train", train_per_class)
    val_records = _build_split("val", val_per_class)

    return DatasetBundle(
        name="synthetic_shapes",
        task_type="multiclass",
        class_names=[c[0] for c in classes],
        train=train_records,
        val=val_records,
    )
