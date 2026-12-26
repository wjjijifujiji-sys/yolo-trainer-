"""Discover detection datasets and prepare an Ultralytics config without editing sources."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from utils.coco_dataset import read_coco

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng", ".mpo"}
IMAGE_DIR = {"images", "image", "imgs", "jpegimages"}
LABEL_DIR = {"labels", "label", "annotations"}
SKIP = {"outputs", "runs", "__pycache__", "node_modules"}


def _directory_parts(name):
    """Treat train_images and images-train as images/train (likewise for labels)."""
    parts = re.split(r"[-_]", name.lower())
    if len(parts) == 2:
        for marker, split in (parts, parts[::-1]):
            if marker in IMAGE_DIR or marker in LABEL_DIR:
                return marker, split
    return (name.lower(),)


def _files(root):
    def fail(error):
        raise error

    for folder, dirs, files in os.walk(root, onerror=fail):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in SKIP)
        for name in sorted(files):
            if not name.startswith("."):
                yield Path(folder) / name


def _split(path):
    for part in reversed(path.parts):
        name = re.sub(r"[-_]?\d{4}$", "", _directory_parts(part)[-1])
        if name in {"val", "valid", "validation", "dev"}:
            return "val"
        if name in {"test", "testing"}:
            return "test"
        if name in {"train", "training"}:
            return "train"
    return "train"


def _config(root, files):
    configs = [p for p in files if p.suffix.lower() in {".yaml", ".yml"}]
    for folder in (True, False):
        choices = []
        for path in configs:
            if (path.parent == root) != folder:
                continue
            known = path.stem.lower() in {"dataset", "data", "coco"}
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            except yaml.YAMLError as exc:
                if known:
                    raise ValueError(f"{path}: {exc}") from exc
                continue
            if isinstance(data, dict) and ("train" in data or "names" in data or "nc" in data):
                choices.append((path, data))
            elif known:
                raise ValueError(f"Invalid dataset YAML: {path}")
        if len(choices) > 1:
            raise ValueError("Multiple dataset YAMLs: " + ", ".join(str(p) for p, _ in choices))
        if choices:
            return choices[0]
    return None, {}


def _resolve(value, *bases):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid dataset path: {value!r}")
    path = Path(value.replace("\\", "/"))
    for base in bases:
        candidate = base / path
        if candidate.exists():
            return candidate.resolve()
    # Some exported datasets retain paths relative to a former config directory.
    local = bases[-1] / value.replace("\\", "/").lstrip("./")
    if not path.is_absolute() and local.exists():
        return local.resolve()
    raise ValueError(f"Dataset path not found: {value}")


def _configured_images(folder, data):
    base = folder / str(data.get("path") or ".")
    selected = {}
    for split in ("train", "val"):
        value = data.get(split, data.get("valid") if split == "val" else None)
        if not value or (split == "val" and value == data.get("train")):
            continue
        count = 0
        for entry in value if isinstance(value, list) else [value]:
            source = _resolve(entry, base, folder)
            if source.is_dir():
                paths = _files(source)
            elif source.suffix.lower() == ".txt":
                paths = (_resolve(line.strip(), source.parent, base, folder)
                         for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip())
            else:
                paths = [source]
            for image in paths:
                if image.suffix.lower() not in IMAGE_EXT:
                    if source.is_dir():
                        continue
                    raise ValueError(f"Expected image: {image}")
                if image in selected and selected[image] != split:
                    raise ValueError(f"Image in both train and val: {image}")
                selected[image] = split
                count += 1
        if not count:
            raise ValueError(f"No images in {split}: {value}")
    return selected


def _relative_key(path, root, markers):
    parts = path.relative_to(root).with_suffix("").parts
    folders = (p for part in parts[:-1] for p in _directory_parts(part))
    return tuple(p for p in folders if p not in markers) + (parts[-1].lower(),)


def _native_label(image):
    # Same mapping as ultralytics.data.utils.img2label_paths.
    marker = os.sep + "images" + os.sep
    return Path((os.sep + "labels" + os.sep).join(str(image).rsplit(marker, 1))).with_suffix(".txt")


def _pairs(root, images, files, missing, orphaned):
    index = defaultdict(list)
    image_keys = set()
    for file in files:
        if file.suffix.lower() in IMAGE_EXT:
            image_keys.add(_relative_key(file, root, IMAGE_DIR))
        elif file.suffix.lower() == ".txt" and file.name.lower() != "classes.txt":
            if any(_directory_parts(p)[0] in LABEL_DIR for p in file.parent.relative_to(root).parts):
                index[_relative_key(file, root, LABEL_DIR)].append(file)
    used = set()
    for image, split in images.items():
        candidates = set(index.get(_relative_key(image, root, IMAGE_DIR), [])) if image.is_relative_to(root) else set()
        for label in {_native_label(image), image.with_suffix(".txt")}:
            if label.is_file():
                candidates.add(label)
        if not candidates:
            missing.append(str(image))
            continue
        if len(candidates) > 1:
            raise ValueError(f"Multiple labels: {image}")
        label = candidates.pop()
        if label in used:
            raise ValueError(f"Label shared by multiple images: {label}")
        used.add(label)
        yield image, split, label
    for key, labels in index.items():
        if key not in image_keys:
            orphaned.extend(str(label) for label in labels if label not in used)


def _read_label(path):
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            category = int(parts[0])
            coords = list(map(float, parts[1:]))
            box = len(coords) == 4 and min(coords[2:]) > 0
            polygon = len(coords) >= 6 and len(coords) % 2 == 0
            if not (0 <= category < 100000 and (box or polygon)
                    and all(math.isfinite(x) and 0 <= x <= 1 for x in coords)):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO label: {path}:{number}") from exc
        yield category


def _names(data, folders, required):
    names = data.get("names")
    if isinstance(names, dict):
        mapping = {int(k): v for k, v in names.items()}
        if set(mapping) != set(range(len(mapping))):
            raise ValueError("YAML names must start at 0 and be consecutive")
        names = [mapping[i] for i in range(len(mapping))]
    if names is None:
        for folder in folders:
            classes = folder / "classes.txt"
            annotations = folder / "annotations.json"
            if classes.is_file():
                names = classes.read_text(encoding="utf-8-sig").splitlines()
                break
            if annotations.is_file():
                cats = json.loads(annotations.read_text(encoding="utf-8-sig")).get("categories")
                if cats and all(isinstance(c, str) for c in cats):
                    names = cats
                    break
    nc = int(data.get("nc", len(names) if names is not None else required))
    if not required <= nc <= 100000:
        raise ValueError(f"Class ID {required - 1} incompatible with nc={nc}")
    if names is None:
        return [f"class_{i}" for i in range(nc)]
    if not isinstance(names, list) or len(names) != nc or any(not str(v).strip() for v in names):
        raise ValueError("Class names do not match nc")
    return [str(v) for v in names]


@dataclass
class Sample:
    image: Path
    split: str
    label: Path | str  # Original TXT path or converted COCO lines.

    def training_path(self, cache):
        if self.label == _native_label(self.image):
            return self.image
        # Ultralytics derives labels from image paths. Stage only incompatible pairs.
        stat = self.image.stat()
        content = self.label.read_text(encoding="utf-8-sig") if isinstance(self.label, Path) else self.label
        # Label edits of the same byte length must also invalidate Ultralytics' cache.
        identity = f"{self.image}:{stat.st_size}:{stat.st_mtime_ns}:{content}"
        key = hashlib.sha256(identity.encode()).hexdigest()
        image = cache / "images" / self.split / (key + self.image.suffix)
        label = _native_label(image)
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            try:
                image.hardlink_to(self.image)
            except OSError:
                shutil.copy2(self.image, image)
        label.write_text(content, encoding="utf-8")
        return image


@dataclass
class Dataset:
    samples: list[Sample]
    names: list[str]
    counts: Counter
    format: str
    config: Path | None
    missing: list[str]
    orphaned: list[str]

    def stats(self):
        train = sum(s.split == "train" for s in self.samples)
        return dict(valid=True, format=self.format, total_images=len(self.samples),
                    train_images=train, val_images=len(self.samples) - train,
                    label_files=len(self.samples) if self.format == "yolo" else 0,
                    classes=sorted(self.counts), class_distribution=dict(self.counts),
                    names=self.names, nc=len(self.names), missing_labels=self.missing,
                    orphan_labels=self.orphaned,
                    config_file=str(self.config) if self.config else None)

    def write(self, root):
        cache = root / ".cache" / "yolo-trainer"
        cache.mkdir(parents=True, exist_ok=True)
        lists = defaultdict(list)
        for sample in self.samples:
            lists[sample.split].append(str(sample.training_path(cache)))
        for split, paths in lists.items():
            (cache / f"{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
        data = dict(path=cache.as_posix(), train="train.txt",
                    val="val.txt" if lists.get("val") else "train.txt",
                    nc=len(self.names), names=self.names)
        output = cache / "dataset.yaml"
        output.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return str(output)


def _discover(root):
    if not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")
    files = list(_files(root))
    config, data = _config(root, files)
    images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    folder = config.parent if config else root
    train_list = folder / "train.txt"
    if (not data.get("train") and train_list.is_file()
            and not any(p.with_suffix(".txt") == train_list for p in images)):
        data["train"] = "train.txt"
        for name in ("val.txt", "valid.txt"):
            if (folder / name).is_file():
                data.setdefault("val", name)
                break
    configured = bool(data.get("train"))
    selected = _configured_images(folder, data) if configured else {}
    coco = read_coco(root, files, images, _split)
    samples = []
    missing, orphaned = [], []
    counts = Counter()
    train_objects = 0
    if coco:
        names, splits, rows = coco
        if "names" in data or "nc" in data:
            names = _names({"names": names, **data}, [], len(names))
        for image, split in (selected or splits).items():
            if image not in rows:
                raise ValueError(f"Image missing from COCO JSON: {image}")
            boxes = rows[image]
            counts.update(cid for cid, _ in boxes)
            if split == "train":
                train_objects += len(boxes)
            content = "".join(f"{cid} " + " ".join(f"{x:.10g}" for x in box) + "\n" for cid, box in boxes)
            samples.append(Sample(image, split, content))
    else:
        if not configured:
            standard = [p for p in images if any(_directory_parts(part)[0] in IMAGE_DIR
                                                 for part in p.parent.relative_to(root).parts)]
            for image in standard or images:
                split = _split(image.parent.relative_to(root))
                if split != "test":
                    selected[image] = split
        if not selected:
            raise ValueError("No training images found")
        for image, split, label in _pairs(root, selected, files, missing, orphaned):
            classes = list(_read_label(label))
            counts.update(classes)
            if split == "train":
                train_objects += len(classes)
            samples.append(Sample(image, split, label))
        folders = [folder, root, root / "labels"]
        names = _names(data, folders, max(counts, default=-1) + 1)
        for split in set(selected.values()):
            if not any(s.split == split for s in samples):
                raise ValueError(f"No matching labels in {split}: {missing[0]}")
    if not train_objects:
        raise ValueError("No labeled training objects found")
    return Dataset(samples, names, counts, "coco" if coco else "yolo", config, missing, orphaned)


class DatasetParser:
    def parse_and_validate(self, dataset_dir: str) -> dict:
        try:
            return _discover(Path(dataset_dir).resolve()).stats()
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            return {"valid": False, "error": str(exc)}

    def create_yaml_config(self, dataset_dir: str) -> str:
        root = Path(dataset_dir).resolve()
        return _discover(root).write(root)
