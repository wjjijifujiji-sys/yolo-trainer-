"""Read COCO detection JSON, normalizing pixel boxes and sparse category IDs."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path


def _box(annotation, width, height):
    x, y, w, h = map(float, annotation["bbox"])
    if not all(map(math.isfinite, (x, y, w, h, width, height))) or min(width, height, w, h) <= 0:
        raise ValueError("Invalid COCO dimensions")
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("COCO box outside image")
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def read_coco(root, files, images, split_for):
    """Return None for non-COCO data, including the app's own annotations.json."""
    candidates = [p for p in files if p.suffix.lower() == ".json"
                  and not p.stem.lower().startswith(("captions_", "person_keypoints_", "stuff_", "panoptic_"))]
    if not candidates:
        return None
    by_name = defaultdict(list)
    for image in images:
        by_name[image.name].append(image)
    categories = {}
    rows = {}
    splits = {}
    for path in candidates:
        match = re.search(r"(?:^|[_-])(train|val|valid|validation|test)\d*$", path.stem.lower())
        split = split_for(Path(match[1]) if match else path.parent.relative_to(root))
        if split == "test":
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            if path.stem.lower().startswith(("instances", "annotations", "_annotations")):
                raise
            continue
        if not isinstance(doc, dict) or not {"images", "annotations", "categories"} <= doc.keys():
            continue
        local_categories = {}
        for cat in doc["categories"]:
            cid, name = int(cat["id"]), str(cat["name"])
            if cid in local_categories or categories.setdefault(cid, name) != name:
                raise ValueError(f"Inconsistent COCO category {cid}: {path}")
            local_categories[cid] = name
        lookup = {}
        for item in doc["images"]:
            filename = Path(item["file_name"].replace("\\", "/"))
            options = [p for p in by_name[filename.name] if p.is_relative_to(root)
                       and (p == path.parent / filename or p.as_posix().endswith("/" + filename.as_posix()))]
            if path.parent / filename in options:
                options = [path.parent / filename]
            if len(options) > 1:
                options = [p for p in options if split_for(p.parent.relative_to(root)) == split]
            if len(options) != 1:
                raise ValueError(f"COCO image missing or ambiguous: {filename} ({path})")
            image = options[0]
            if image in rows or item["id"] in lookup:
                raise ValueError(f"Duplicate COCO image: {image}")
            width, height = float(item["width"]), float(item["height"])
            if not (0 < width < math.inf and 0 < height < math.inf):
                raise ValueError(f"Invalid COCO image size: {image}")
            lookup[item["id"]] = image, width, height
            rows[image] = []
            splits[image] = split if match else split_for(image.parent.relative_to(root))
        for ann in doc["annotations"]:
            if ann.get("iscrowd"):
                continue
            cid = int(ann["category_id"])
            if ann["image_id"] not in lookup or cid not in local_categories:
                raise ValueError(f"Unknown COCO image/category ID: {path}")
            image, width, height = lookup[ann["image_id"]]
            rows[image].append((cid, _box(ann, width, height)))
    if not rows:
        return None
    ids = {key: i for i, key in enumerate(sorted(categories))}
    names = [categories[key] for key in ids]
    return names, splits, {image: [(ids[cid], box) for cid, box in boxes] for image, boxes in rows.items()}
