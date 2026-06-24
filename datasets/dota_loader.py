from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

DOTA_CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]
CLASS_TO_ID = {name: i for i, name in enumerate(DOTA_CLASSES)}


def get_dota_annotation_path_from_imgdir(img_path):
    img_dir = Path(img_path)
    ann_dir = img_dir.parent / "annotations" / "version1.0"
    return str(ann_dir.resolve())


def _load_dota_annotations(ann_dir):
    ann_dir = Path(ann_dir)
    if not ann_dir.exists():
        return {}
    img_to_anns = defaultdict(list)
    for ann_file in sorted(ann_dir.glob("*.txt")):
        img_name = f"{ann_file.stem}.png"
        lines = ann_file.read_text().strip().splitlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            x1, y1, x2, y2, x3, y3, x4, y4 = map(float, parts[:8])
            cls_name = parts[8]
            if cls_name not in CLASS_TO_ID:
                continue
            cls_id = CLASS_TO_ID[cls_name]
            img_to_anns[img_name].append((cls_id, x1, y1, x2, y2, x3, y3, x4, y4))
    return dict(img_to_anns)


def inject_dota_labels(dataset, ann_path):
    img_to_anns = _load_dota_annotations(ann_path)

    for lb in dataset.labels:
        im_file = Path(lb["im_file"])
        anns = img_to_anns.get(im_file.name)
        if anns is None:
            lb["cls"] = np.empty((0, 1), dtype=np.float32)
            lb["bboxes"] = np.empty((0, 4), dtype=np.float32)
            lb["segments"] = []
            continue

        img = cv2.imread(str(im_file))
        if img is None:
            lb["cls"] = np.empty((0, 1), dtype=np.float32)
            lb["bboxes"] = np.empty((0, 4), dtype=np.float32)
            lb["segments"] = []
            continue
        img_h, img_w = img.shape[:2]

        cls_list = []
        bbox_list = []
        seg_list = []
        for ann in anns:
            cls_id, x1, y1, x2, y2, x3, y3, x4, y4 = ann
            xs = np.array([x1, x2, x3, x4])
            ys = np.array([y1, y2, y3, y4])
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            cx = (x_min + x_max) / 2.0 / img_w
            cy = (y_min + y_max) / 2.0 / img_h
            bw = (x_max - x_min) / img_w
            bh = (y_max - y_min) / img_h

            cls_list.append(cls_id)
            bbox_list.append([cx, cy, bw, bh])
            seg_list.append(np.array([[x1 / img_w, y1 / img_h],
                                      [x2 / img_w, y2 / img_h],
                                      [x3 / img_w, y3 / img_h],
                                      [x4 / img_w, y4 / img_h]], dtype=np.float32))

        lb["cls"] = np.array(cls_list, dtype=np.float32).reshape(-1, 1)
        lb["bboxes"] = np.array(bbox_list, dtype=np.float32).reshape(-1, 4)
        lb["segments"] = seg_list


def rewrite_cache(dataset):
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import save_dataset_cache_file, get_hash

    labels = dataset.labels
    im_files = dataset.im_files
    label_files = dataset.label_files

    nf = sum(1 for lb in labels if len(lb["cls"]) > 0)
    ne = sum(1 for lb in labels if len(lb["cls"]) == 0)

    cache_path = Path(label_files[0]).parent.with_suffix(".cache")
    cache = {
        "labels": labels,
        "hash": get_hash(label_files + im_files),
        "results": (nf, 0, ne, 0, len(labels)),
        "msgs": [],
    }
    save_dataset_cache_file(dataset.prefix, cache_path, cache, DATASET_CACHE_VERSION)


def build_dota_cache(cache_path, img_path, ann_path, prefix="dota: "):
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import save_dataset_cache_file, get_hash, IMG_FORMATS, img2label_paths

    img_to_anns = _load_dota_annotations(ann_path)

    im_files = sorted(
        str(p) for p in Path(img_path).iterdir()
        if p.suffix.lower()[1:] in IMG_FORMATS
    )
    if not im_files:
        raise FileNotFoundError(f"No images found in {img_path}")

    label_files = img2label_paths(im_files)

    labels = []
    for im_file in im_files:
        im_name = Path(im_file).name
        anns = img_to_anns.get(im_name)

        if anns is None or len(anns) == 0:
            labels.append({
                "im_file": im_file,
                "shape": (0, 0),
                "cls": np.empty((0, 1), dtype=np.float32),
                "bboxes": np.empty((0, 4), dtype=np.float32),
                "segments": [],
                "keypoints": np.zeros((0, 3), dtype=np.float32),
                "normalized": True,
                "bbox_format": "xywh",
            })
            continue

        img = cv2.imread(im_file)
        if img is None:
            labels.append({
                "im_file": im_file,
                "shape": (0, 0),
                "cls": np.empty((0, 1), dtype=np.float32),
                "bboxes": np.empty((0, 4), dtype=np.float32),
                "segments": [],
                "keypoints": np.zeros((0, 3), dtype=np.float32),
                "normalized": True,
                "bbox_format": "xywh",
            })
            continue
        img_h, img_w = img.shape[:2]
        shape = (img_h, img_w)

        cls_list = []
        bbox_list = []
        seg_list = []
        for ann in anns:
            cls_id, x1, y1, x2, y2, x3, y3, x4, y4 = ann
            xs = np.array([x1, x2, x3, x4])
            ys = np.array([y1, y2, y3, y4])
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            cx = (x_min + x_max) / 2.0 / img_w
            cy = (y_min + y_max) / 2.0 / img_h
            bw = (x_max - x_min) / img_w
            bh = (y_max - y_min) / img_h

            cls_list.append(cls_id)
            bbox_list.append([cx, cy, bw, bh])
            seg_list.append(np.array([[x1 / img_w, y1 / img_h],
                                      [x2 / img_w, y2 / img_h],
                                      [x3 / img_w, y3 / img_h],
                                      [x4 / img_w, y4 / img_h]], dtype=np.float32))

        labels.append({
            "im_file": im_file,
            "shape": shape,
            "cls": np.array(cls_list, dtype=np.float32).reshape(-1, 1),
            "bboxes": np.array(bbox_list, dtype=np.float32).reshape(-1, 4),
            "segments": seg_list,
            "keypoints": np.zeros((0, 3), dtype=np.float32),
            "normalized": True,
            "bbox_format": "xywh",
        })

    nf = sum(1 for lb in labels if len(lb["cls"]) > 0)
    ne = sum(1 for lb in labels if len(lb["cls"]) == 0)

    cache = {
        "labels": labels,
        "hash": get_hash(label_files + im_files),
        "results": (nf, 0, ne, 0, len(labels)),
        "msgs": [],
    }
    save_dataset_cache_file(prefix, Path(cache_path), cache, DATASET_CACHE_VERSION)
