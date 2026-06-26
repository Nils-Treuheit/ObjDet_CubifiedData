import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _load_coco_json(json_path):
    with open(json_path) as f:
        return json.load(f)


def _build_coco_index(coco):
    name_to_id = {}
    id_to_img = {}
    for img in coco["images"]:
        name_to_id[img["file_name"]] = img["id"]
        id_to_img[img["id"]] = img
    return name_to_id, id_to_img


def _build_category_map(coco):
    sorted_cats = sorted(coco["categories"], key=lambda c: c["id"])
    return {cat["id"]: i for i, cat in enumerate(sorted_cats)}


def _build_image_annotations(coco, cat_map):
    img_to_anns = defaultdict(list)
    for ann in coco["annotations"]:
        cls_id = cat_map.get(ann["category_id"])
        if cls_id is None:
            continue
        x, y, w, h = ann["bbox"]
        seg = ann.get("segmentation")
        if isinstance(seg, list) and len(seg) > 0 and isinstance(seg[0], list):
            seg = seg[0]
        else:
            seg = None
        img_to_anns[ann["image_id"]].append((cls_id, x, y, w, h, seg))
    return img_to_anns


def get_annotation_path_from_imgdir(img_path):
    img_dir = Path(img_path)
    return str((img_dir.parent / "annotations" / f"instances_{img_dir.name}.json").resolve())


def inject_coco_labels(dataset, ann_path, use_obb=False):
    coco = _load_coco_json(ann_path)
    name_to_id, id_to_img = _build_coco_index(coco)
    cat_map = _build_category_map(coco)
    img_to_anns = _build_image_annotations(coco, cat_map)

    for lb in dataset.labels:
        im_file = Path(lb["im_file"])
        img_id = name_to_id.get(im_file.name)
        if img_id is None:
            lb["cls"] = np.empty((0, 1), dtype=np.float32)
            lb["bboxes"] = np.empty((0, 4), dtype=np.float32)
            lb["segments"] = []
            continue

        img_info = id_to_img[img_id]
        img_w, img_h = img_info["width"], img_info["height"]

        anns = img_to_anns.get(img_id, [])
        if not anns:
            lb["cls"] = np.empty((0, 1), dtype=np.float32)
            lb["bboxes"] = np.empty((0, 4), dtype=np.float32)
            lb["segments"] = []
            continue

        cls_list = []
        bbox_list = []
        seg_list = []
        for cls_id, x, y, w, h, seg in anns:
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h
            cls_list.append(cls_id)
            bbox_list.append([cx, cy, nw, nh])
            if use_obb:
                if seg is not None and len(seg) >= 6:
                    pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
                    rect = cv2.minAreaRect(pts)
                    box = cv2.boxPoints(rect)
                    box[:, 0] /= img_w
                    box[:, 1] /= img_h
                    seg_list.append(box.astype(np.float32))
                else:
                    x1_n = x / img_w
                    y1_n = y / img_h
                    x2_n = (x + w) / img_w
                    y2_n = (y + h) / img_h
                    seg_list.append(np.array([[x1_n, y1_n], [x2_n, y1_n],
                                              [x2_n, y2_n], [x1_n, y2_n]], dtype=np.float32))

        lb["cls"] = np.array(cls_list, dtype=np.float32).reshape(-1, 1)
        lb["bboxes"] = np.array(bbox_list, dtype=np.float32).reshape(-1, 4)
        if use_obb:
            lb["segments"] = seg_list
        else:
            lb["segments"] = []


def rewrite_cache(dataset):
    """Overwrite the on-disk .cache file with the current in-memory labels."""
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


def build_coco_cache(cache_path, img_path, ann_path, prefix="coco: ", use_obb=False):
    """Build a .cache file from COCO JSON, avoiding per-image disk scan."""
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import save_dataset_cache_file, get_hash, IMG_FORMATS, img2label_paths

    coco = _load_coco_json(ann_path)
    name_to_id, id_to_img = _build_coco_index(coco)
    cat_map = _build_category_map(coco)
    img_to_anns = _build_image_annotations(coco, cat_map)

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
        img_id = name_to_id.get(im_name)
        if img_id is None:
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

        img_info = id_to_img[img_id]
        shape = (img_info["height"], img_info["width"])
        anns = img_to_anns.get(img_id, [])

        if not anns:
            labels.append({
                "im_file": im_file,
                "shape": shape,
                "cls": np.empty((0, 1), dtype=np.float32),
                "bboxes": np.empty((0, 4), dtype=np.float32),
                "segments": [],
                "keypoints": np.zeros((0, 3), dtype=np.float32),
                "normalized": True,
                "bbox_format": "xywh",
            })
            continue

        cls_list = []
        bbox_list = []
        seg_list = []
        img_w, img_h = img_info["width"], img_info["height"]
        for cls_id, x, y, w, h, seg in anns:
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h
            cls_list.append(cls_id)
            bbox_list.append([cx, cy, nw, nh])
            if use_obb:
                if seg is not None and len(seg) >= 6:
                    pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
                    rect = cv2.minAreaRect(pts)
                    box = cv2.boxPoints(rect)
                    box[:, 0] /= img_w
                    box[:, 1] /= img_h
                    seg_list.append(box.astype(np.float32))
                else:
                    x1_n = x / img_w
                    y1_n = y / img_h
                    x2_n = (x + w) / img_w
                    y2_n = (y + h) / img_h
                    seg_list.append(np.array([[x1_n, y1_n], [x2_n, y1_n],
                                              [x2_n, y2_n], [x1_n, y2_n]], dtype=np.float32))

        labels.append({
            "im_file": im_file,
            "shape": shape,
            "cls": np.array(cls_list, dtype=np.float32).reshape(-1, 1),
            "bboxes": np.array(bbox_list, dtype=np.float32).reshape(-1, 4),
            "segments": seg_list if use_obb else [],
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
