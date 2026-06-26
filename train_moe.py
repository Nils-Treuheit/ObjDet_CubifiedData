#!/usr/bin/env python3
"""Train MoE YOLO26 OBB model: normal head (COCO 0–79 + DOTA 80–94) + cube head (0–65) + gate."""

import argparse
import hashlib
import math
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.data.augment import (
    Compose,
    Format,
    LetterBox,
    RandomFlip,
)
from ultralytics.nn.modules import OBB26
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.ops import xyxyxyxy2xywhr

from datasets.coco_loader import inject_coco_labels
from datasets.cube_augmenter import OnTheFlyCubeAugmentation
from datasets.dota_loader import inject_dota_labels
from models.losses import BalancedFocalOBBLoss, compute_instance_weights
from models.moe_model import MoEYOLO

# ---------------------------------------------------------------------------
# 1. Image-list builder: collect COCO + DOTA training images with labels
# ---------------------------------------------------------------------------

DOTA_CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]
DOTA_NAME_TO_ID = {n: i for i, n in enumerate(DOTA_CLASSES)}
DOTA_OFFSET = 80


def _load_coco_json_labels(json_path):
    import json
    with open(json_path) as f:
        coco = json.load(f)
    name_to_id = {}
    id_to_img = {}
    for img in coco["images"]:
        name_to_id[img["file_name"]] = img["id"]
        id_to_img[img["id"]] = img
    sorted_cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_map = {cat["id"]: i for i, cat in enumerate(sorted_cats)}
    img_to_anns = {}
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
        img_to_anns.setdefault(ann["image_id"], []).append((cls_id, x, y, w, h, seg))
    return name_to_id, id_to_img, img_to_anns, cat_map


def _load_dota_txt_labels(ann_dir):
    ann_dir = Path(ann_dir)
    img_to_anns = {}
    for ann_file in sorted(ann_dir.glob("*.txt")):
        img_name = f"{ann_file.stem}.png"
        lines = ann_file.read_text().strip().splitlines()
        entries = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            x1, y1, x2, y2, x3, y3, x4, y4 = map(float, parts[:8])
            cls_name = parts[8]
            cls_id = DOTA_NAME_TO_ID.get(cls_name)
            if cls_id is None:
                continue
            entries.append((cls_id + DOTA_OFFSET, x1, y1, x2, y2, x3, y3, x4, y4))
        if entries:
            img_to_anns[img_name] = entries
    return img_to_anns


def _corners2obb4(corners):
    """Convert [x1,y1,x2,y2,x3,y3,x4,y4] to normalized 4-corner (4,2) array."""
    return np.array(corners, dtype=np.float32).reshape(4, 2)


def _parse_4pt_corners(label_row):
    """Extract 4 corners from a label row like [cls, x1,y1,x2,y2,x3,y3,x4,y4]"""
    return np.array(label_row[1:], dtype=np.float32).reshape(4, 2)


def build_image_list(coco_cfg, dota_cfg):
    """Return list of dicts with keys: im_file, img_h, img_w, obb_labels (N,9).
    
    obb_labels: [cls, x1_n, y1_n, ..., x4_n, y4_n] normalized 0-1.
    COCO cls 0–79; DOTA cls 80–94.
    """
    records = []
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    # ---- COCO ----
    coco_root = Path(coco_cfg.get("path", "."))
    coco_train = coco_root / "train2017"
    coco_ann = coco_root / "annotations" / "instances_train2017.json"
    if coco_train.exists() and coco_ann.exists():
        name_to_id, id_to_img, img_to_anns, cat_map = _load_coco_json_labels(str(coco_ann))
        count = 0
        for im_file in sorted(coco_train.iterdir()):
            if im_file.suffix.lower() not in img_exts:
                continue
            img_id = name_to_id.get(im_file.name)
            if img_id is None:
                continue
            img_info = id_to_img[img_id]
            h, w = img_info["height"], img_info["width"]
            anns = img_to_anns.get(img_id, [])
            obb_rows = []
            for item in anns:
                cls_id, x, y, bw, bh = item[:5]
                seg = item[5] if len(item) > 5 else None
                if seg is not None and len(seg) >= 6:
                    pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
                    rect = cv2.minAreaRect(pts)
                    box = cv2.boxPoints(rect)
                    box[:, 0] /= w
                    box[:, 1] /= h
                    x1_n, y1_n = box[0]
                    x2_n, y2_n = box[1]
                    x3_n, y3_n = box[2]
                    x4_n, y4_n = box[3]
                else:
                    x1_n = x / w
                    y1_n = y / h
                    x2_n = (x + bw) / w
                    y2_n = y / h
                    x3_n = (x + bw) / w
                    y3_n = (y + bh) / h
                    x4_n = x / w
                    y4_n = (y + bh) / h
                obb_rows.append([float(cls_id), x1_n, y1_n, x2_n, y2_n, x3_n, y3_n, x4_n, y4_n])
            if obb_rows:
                records.append({
                    "im_file": str(im_file),
                    "img_h": h,
                    "img_w": w,
                    "obb_labels": np.array(obb_rows, dtype=np.float32),
                })
                count += 1
        print(f"[MoE] COCO: {count} images with labels")

    # ---- DOTA ----
    dota_root = Path(dota_cfg.get("path", "."))
    dota_train = dota_root / "train" / "images"
    dota_ann = dota_root / "train" / "annotations" / "version1.0"
    if dota_train.exists() and dota_ann.exists():
        img_to_anns = _load_dota_txt_labels(dota_ann)
        count = 0
        for im_file in sorted(dota_train.iterdir()):
            if im_file.suffix.lower() not in img_exts:
                continue
            anns = img_to_anns.get(im_file.name, [])
            if not anns:
                continue
            img = cv2.imread(str(im_file))
            if img is None:
                continue
            h, w = img.shape[:2]
            obb_rows = []
            for cls_id, x1, y1, x2, y2, x3, y3, x4, y4 in anns:
                obb_rows.append([
                    float(cls_id),
                    x1 / w, y1 / h, x2 / w, y2 / h,
                    x3 / w, y3 / h, x4 / w, y4 / h,
                ])
            if obb_rows:
                records.append({
                    "im_file": str(im_file),
                    "img_h": h,
                    "img_w": w,
                    "obb_labels": np.array(obb_rows, dtype=np.float32),
                })
                count += 1
        print(f"[MoE] DOTA: {count} images with labels")

    print(f"[MoE] Total: {len(records)} images")
    return records


def build_cached_image_list(coco_cfg, dota_cfg, cache_dir="datasets/.cache", rebuild=False):
    """Build or load cached joint COCO+DOTAv1 image list.

    The records are pickled to disk so subsequent runs start instantly.
    The cache key is derived from the data YAML paths so it invalidates when
    you change data sources.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coco_path = Path(coco_cfg.get("path", "."))
    dota_path = Path(dota_cfg.get("path", "."))
    key_str = f"{coco_path.resolve()}:{dota_path.resolve()}"
    cache_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]
    cache_path = cache_dir / f"joint_records_{cache_hash}.pkl"

    if cache_path.exists() and not rebuild:
        print(f"[MoE] Loading cached records from {cache_path}...", end="", flush=True)
        t0 = time.time()
        with open(cache_path, "rb") as f:
            records = pickle.load(f)
        print(f"\r[MoE] Loaded {len(records)} cached records ({time.time()-t0:.1f}s)")
        return records

    print(f"[MoE] Building joint COCO+DOTAv1 records (cache miss)...")
    records = build_image_list(coco_cfg, dota_cfg)
    t0 = time.time()
    with open(cache_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[MoE] Cached {len(records)} records to {cache_path} ({time.time()-t0:.1f}s)")
    return records


# ---------------------------------------------------------------------------
# 2. MoE Dataset
# ---------------------------------------------------------------------------

class MoEDataset(Dataset):
    """Yields img tensor + separated normal/cube labels + has_cubes flag.

    Augmentation pipeline (when *augment=True*):

       cube_aug → [Mosaic] → [MixUp] → RandomPerspective → HSV → flip
                ↑                             ↑
          per-image base              replaces manual letterbox

    Probabilities ramp linearly from 0 at *aug_start_epoch* to
    full values at *aug_end_epoch* — call ``set_epoch(epoch)`` each epoch.
    """

    def __init__(self, records, cube_aug, imgsz=640, augment=True,
                 aug_start_epoch=10, aug_end_epoch=150):
        self.records = records
        self.cube_aug = cube_aug
        self.imgsz = imgsz
        self.augment = augment
        self.aug_start_epoch = aug_start_epoch
        self.aug_end_epoch = aug_end_epoch
        self.epoch = 0
        # Current ramp fraction (set by set_epoch)
        self._pf = 0.0

    def set_epoch(self, epoch):
        """Update epoch — recomputes augmentation probabilities."""
        self.epoch = epoch
        if epoch <= self.aug_start_epoch:
            self._pf = 0.0
        elif epoch >= self.aug_end_epoch:
            self._pf = 1.0
        else:
            self._pf = (epoch - self.aug_start_epoch) / (self.aug_end_epoch - self.aug_start_epoch)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = cv2.imread(rec["im_file"])
        if img is None:
            raise FileNotFoundError(f"Cannot read {rec['im_file']}")
        h, w = img.shape[:2]

        labels9 = rec["obb_labels"].copy()

        # ── Step 1: cube augmentation (always, base of everything) ──────
        img, labels9 = self.cube_aug(img, labels9)

        if self.augment:
            # ── Step 2: Mosaic (combine 4 cubified images) ────────────
            if self._pf > 0 and random.random() < self._pf * 0.75:
                img, labels9 = self._mosaic4(img, labels9, idx)

            # ── Step 3: MixUp (alpha blend second cubified image) ────
            if self._pf > 0 and random.random() < self._pf * 0.5:
                img, labels9 = self._mixup(img, labels9)

            # ── Step 4: Random Perspective (replaces manual letterbox) ─
            #   scale 0.6×–1.4×, translate ±10%, shear ±3°, no rotation
            img, labels9 = self._random_perspective(
                img, labels9,
                degrees=0,
                translate=0.1 * self._pf,
                scale=0.4 * self._pf,
                shear=3.0 * self._pf,
                perspective=0.0,
            )

            # ── Step 5: HSV jitter ──────────────────────────────────────
            if self._pf > 0 and random.random() < self._pf:
                img = self._hsv_jitter(img, h_gain=0.015 * self._pf,
                                       s_gain=0.7 * self._pf, v_gain=0.4 * self._pf)

            # ── Step 6: Random horizontal flip ──────────────────────────
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                labels9 = self._fliplr_labels(labels9, self.imgsz)
        else:
            # Validation: deterministic letterbox + adjust labels
            img, labels9 = self._letterbox_transform(img, labels9)

        # Normalise image to float CHW tensor
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)

        # Separate normal vs cube labels by class ID (works with mosaic/mixup)
        CUBE_OFFSET = 1000
        if len(labels9) > 0:
            cube_mask = labels9[:, 0] >= CUBE_OFFSET
            orig_9 = labels9[~cube_mask]
            cube_9 = labels9[cube_mask].copy()
            if len(cube_9) > 0:
                cube_9[:, 0] -= CUBE_OFFSET  # map back to 0-65
        else:
            orig_9 = np.empty((0, 9), dtype=np.float32)
            cube_9 = np.empty((0, 9), dtype=np.float32)
        has_cubes = len(cube_9) > 0

        # Convert 9-format to xywhr for OBB loss
        normal_bboxes = self._to_xywhr(orig_9) if len(orig_9) > 0 else np.empty((0, 5), dtype=np.float32)
        normal_cls = orig_9[:, 0:1].copy() if len(orig_9) > 0 else np.empty((0, 1), dtype=np.float32)

        cube_bboxes = self._to_xywhr(cube_9) if len(cube_9) > 0 else np.empty((0, 5), dtype=np.float32)
        cube_cls = cube_9[:, 0:1].copy() if len(cube_9) > 0 else np.empty((0, 1), dtype=np.float32)

        return {
            "img": img_tensor,
            "normal_cls": torch.from_numpy(normal_cls),
            "normal_bboxes": torch.from_numpy(normal_bboxes),
            "cube_cls": torch.from_numpy(cube_cls),
            "cube_bboxes": torch.from_numpy(cube_bboxes),
            "has_cubes": torch.tensor(has_cubes, dtype=torch.float32),
            "im_file": rec["im_file"],
        }

    # ── legacy helpers (kept for validation path) ──────────────────────

    def _letterbox(self, img, target_sz):
        h, w = img.shape[:2]
        scale = target_sz / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (target_sz - new_w) // 2
        pad_h = (target_sz - new_h) // 2
        canvas = np.full((target_sz, target_sz, 3), 114, dtype=np.uint8)
        canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        return canvas, (new_w, new_h), (pad_w, pad_h), scale

    def _fliplr_labels(self, labels9, _img_w_unused):
        if len(labels9) == 0:
            return labels9
        flipped = labels9.copy()
        for i in range(4):
            flipped[:, 1 + i * 2] = 1.0 - labels9[:, 1 + i * 2]
        for i in range(len(flipped)):
            x = flipped[i, 1::2].copy()
            y = flipped[i, 2::2].copy()
            flipped[i, 1::2] = [x[3], x[2], x[1], x[0]]
            flipped[i, 2::2] = [y[3], y[2], y[1], y[0]]
        return flipped

    def _to_xywhr(self, labels9):
        if len(labels9) == 0:
            return np.empty((0, 5), dtype=np.float32)
        corners = labels9[:, 1:].reshape(-1, 8).astype(np.float32)
        with torch.no_grad():
            xywhr = xyxyxyxy2xywhr(torch.from_numpy(corners)).numpy()
        return xywhr

    def _letterbox_transform(self, img, labels9):
        """Letterbox + label adjustment (for validation)."""
        img_out, (new_w, new_h), (pad_w, pad_h), scale = self._letterbox(img, self.imgsz)
        orig_w, orig_h = img.shape[1], img.shape[0]
        if len(labels9) > 0:
            labels9 = self._adjust_labels(labels9, orig_w, orig_h, new_w, new_h, pad_w, pad_h, scale)
        return img_out, labels9

    def _adjust_labels(self, labels9, orig_w, orig_h, new_w, new_h, pad_w, pad_h, scale):
        if len(labels9) == 0:
            return labels9
        adjusted = labels9.copy()
        for i in range(4):
            adjusted[:, 1 + i * 2] = labels9[:, 1 + i * 2] * orig_w * scale + pad_w
            adjusted[:, 2 + i * 2] = labels9[:, 2 + i * 2] * orig_h * scale + pad_h
        target_sz = self.imgsz
        adjusted[:, 1::2] /= target_sz
        adjusted[:, 2::2] /= target_sz
        return adjusted

    # ── New augmentation methods ───────────────────────────────────────

    def _random_perspective(self, img, labels9, degrees=0, translate=0.1,
                            scale=0.4, shear=3.0, perspective=0.0):
        """Affine transform (scale, crop, shear, letterbox) → fixed imgsz.

        Closely follows ultralytics' ``RandomPerspective`` but works
        directly on our ``(N,9)`` OBB corner format.
        """
        h, w = img.shape[:2]
        target = self.imgsz

        # ---- build 3×3 transform matrix ----
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -w / 2.0
        C[1, 2] = -h / 2.0

        P_mat = np.eye(3, dtype=np.float32)
        P_mat[2, 0] = random.uniform(-perspective, perspective)
        P_mat[2, 1] = random.uniform(-perspective, perspective)

        R = np.eye(3, dtype=np.float32)
        a = random.uniform(-degrees, degrees)
        s_scale = random.uniform(max(0.3, 1.0 - scale), 1.0 + scale)
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s_scale)

        S_mat = np.eye(3, dtype=np.float32)
        S_mat[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)
        S_mat[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)

        T_mat = np.eye(3, dtype=np.float32)
        T_mat[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * target
        T_mat[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * target

        M = T_mat @ S_mat @ R @ P_mat @ C

        # ---- warp image ----
        if perspective != 0:
            img_out = cv2.warpPerspective(img, M, (target, target),
                                          borderValue=(114, 114, 114))
        else:
            img_out = cv2.warpAffine(img, M[:2], (target, target),
                                     borderValue=(114, 114, 114))

        # ---- warp labels ----
        if len(labels9) == 0:
            return img_out, labels9

        n = len(labels9)
        corners = labels9[:, 1:].reshape(-1, 8).astype(np.float32)  # (N,8)
        xy = np.ones((n * 4, 3), dtype=np.float32)
        xy[:, :2] = corners.reshape(n * 4, 2)  # (N*4, 2)
        xy[:, 0] *= w
        xy[:, 1] *= h

        xy_t = xy @ M.T  # (N*4, 3)
        if perspective != 0:
            xy_t = xy_t[:, :2] / xy_t[:, 2:3]
        else:
            xy_t = xy_t[:, :2]

        new_corners = xy_t.reshape(n, 4, 2)  # (N, 4, 2)  pixel coords

        # ---- compute original areas (pixel) for filtering ----
        def _poly_area(pts):
            xs = pts[:, 0]
            ys = pts[:, 1]
            return 0.5 * abs((xs * np.roll(ys, 1) - ys * np.roll(xs, 1)).sum())

        old_c = corners.reshape(n, 4, 2).copy()
        old_c[:, :, 0] *= w
        old_c[:, :, 1] *= h
        old_areas = np.array([_poly_area(p) for p in old_c], dtype=np.float32)
        new_areas = np.array([_poly_area(p) for p in new_corners], dtype=np.float32)

        area_ok = new_areas / (old_areas + 1e-16) > 0.01

        xs = new_corners[:, :, 0]
        ys = new_corners[:, :, 1]
        wh_ok = (xs.max(1) - xs.min(1) > 2) & (ys.max(1) - ys.min(1) > 2)

        keep = area_ok & wh_ok

        labels9 = labels9[keep].copy()
        new_corners = new_corners[keep]

        if len(labels9) > 0:
            new_corners[:, :, 0] = new_corners[:, :, 0].clip(0, target - 1)
            new_corners[:, :, 1] = new_corners[:, :, 1].clip(0, target - 1)
            new_corners[:, :, 0] /= target
            new_corners[:, :, 1] /= target
            labels9[:, 1:] = new_corners.reshape(-1, 8)

        return img_out, labels9

    @staticmethod
    def _hsv_jitter(img, h_gain=0.015, s_gain=0.7, v_gain=0.4):
        """HSV colour jitter (copies ultralytics ``augment_hsv``)."""
        dtype = img.dtype
        img = img.astype(np.float32) / 255.0

        # Sample gains
        dh = random.uniform(-h_gain, h_gain)
        ds = random.uniform(1.0 - s_gain, 1.0 + s_gain)
        dv = random.uniform(1.0 - v_gain, 1.0 + v_gain)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + dh * 180.0) % 180.0   # H [0,180]
        hsv[..., 1] = (hsv[..., 1] * ds).clip(0, 1)         # S [0,1]
        hsv[..., 2] = (hsv[..., 2] * dv).clip(0, 1)         # V [0,1]

        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return (img * 255.0).clip(0, 255).astype(dtype)

    def _mosaic4(self, img, labels9, idx):
        """Composite 4 cubified images onto 2× canvas.

        Each image is **independently cubified** first, then arranged in a
        2×2 grid with a random centre seam.  The canvas is later cropped
        back to ``imgsz`` by ``_random_perspective``.
        """
        s2 = self.imgsz * 2
        yc = int(random.uniform(self.imgsz * 0.5, self.imgsz * 1.5))
        xc = int(random.uniform(self.imgsz * 0.5, self.imgsz * 1.5))

        canvas = np.full((s2, s2, 3), 114, dtype=np.uint8)
        all_lbs = [labels9.copy()]

        source_images = [(img, labels9)]
        for _ in range(3):
            ridx = random.randint(0, len(self.records) - 1)
            rec = self.records[ridx]
            _im = cv2.imread(rec["im_file"])
            if _im is None:
                # Fallback: reuse current image
                source_images.append((img.copy(), labels9.copy()))
            else:
                _lb = rec["obb_labels"].copy()
                _im, _lb = self.cube_aug(_im, _lb)
                source_images.append((_im, _lb))

        quadrants = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for i, ((img_i, lb_i), (qy, qx)) in enumerate(zip(source_images, quadrants)):
            h_i, w_i = img_i.shape[:2]
            s = random.uniform(0.5, 1.5) * self.imgsz / max(h_i, w_i)
            nw, nh = max(1, int(w_i * s)), max(1, int(h_i * s))
            im_r = cv2.resize(img_i, (nw, nh), interpolation=cv2.INTER_LINEAR)

            if i == 0:
                x1a, y1a = xc - nw, yc - nh
            elif i == 1:
                x1a, y1a = xc, yc - nh
            elif i == 2:
                x1a, y1a = xc - nw, yc
            else:
                x1a, y1a = xc, yc

            # Compute target region (clamped to canvas) and matching source region
            x1a_t = max(0, x1a)
            y1a_t = max(0, y1a)
            x2a_t = min(s2, x1a + nw)
            y2a_t = min(s2, y1a + nh)

            x1s = max(0, -x1a)
            y1s = max(0, -y1a)

            tw = x2a_t - x1a_t
            th = y2a_t - y1a_t
            if tw > 0 and th > 0:
                canvas[y1a_t:y2a_t, x1a_t:x2a_t] = im_r[y1s:y1s + th, x1s:x1s + tw]

            # Offset labels
            if len(lb_i) > 0:
                adj = lb_i.copy()
                offset_x = x1a_t - x1s
                offset_y = y1a_t - y1s
                for j in range(4):
                    adj[:, 1 + j * 2] = lb_i[:, 1 + j * 2] * w_i * s + offset_x
                    adj[:, 2 + j * 2] = lb_i[:, 2 + j * 2] * h_i * s + offset_y
                all_lbs.append(adj)

        if len(all_lbs) > 1:
            cat = np.concatenate([a for a in all_lbs if len(a) > 0], axis=0)
            cat[:, 1::2] /= s2
            cat[:, 2::2] /= s2
            n_orig = len(labels9)  # original count from this image
            return canvas, cat
        return canvas, labels9

    def _mixup(self, img, labels9):
        """Alpha-blend current image with another cubified image."""
        ridx = random.randint(0, len(self.records) - 1)
        rec = self.records[ridx]
        im2 = cv2.imread(rec["im_file"])
        if im2 is None:
            return img, labels9
        lb2 = rec["obb_labels"].copy()
        im2, lb2 = self.cube_aug(im2, lb2)

        # Resize im2 to match current canvas
        h, w = img.shape[:2]
        im2 = cv2.resize(im2, (w, h), interpolation=cv2.INTER_LINEAR)

        r = np.random.beta(8.0, 8.0)  # α ∼ Beta(8,8) → typically ~0.5
        img = (img * r + im2 * (1 - r)).astype(np.uint8)

        labels9 = np.concatenate([labels9, lb2], axis=0)
        return img, labels9


def moe_collate(batch):
    """Custom collate: builds normal_batch, cube_batch, gate_targets."""
    imgs = torch.stack([b["img"] for b in batch], 0)

    # Normal labels from all samples
    normal_cls_list = []
    normal_bboxes_list = []
    normal_batch_idx = []
    for i, b in enumerate(batch):
        nc = b["normal_cls"].shape[0]
        if nc > 0:
            normal_cls_list.append(b["normal_cls"])
            normal_bboxes_list.append(b["normal_bboxes"])
            normal_batch_idx.append(torch.full((nc,), i, dtype=torch.long))

    normal_batch = {
        "img": imgs,
        "cls": torch.cat(normal_cls_list, 0) if normal_cls_list else torch.zeros((0, 1)),
        "bboxes": torch.cat(normal_bboxes_list, 0) if normal_bboxes_list else torch.zeros((0, 5)),
        "batch_idx": torch.cat(normal_batch_idx, 0) if normal_batch_idx else torch.zeros((0,), dtype=torch.long),
    }

    # Cube labels only from cube-augmented samples
    cube_cls_list = []
    cube_bboxes_list = []
    cube_batch_idx = []
    for i, b in enumerate(batch):
        if b["has_cubes"].item() > 0.5:
            cc = b["cube_cls"].shape[0]
            if cc > 0:
                cube_cls_list.append(b["cube_cls"])
                cube_bboxes_list.append(b["cube_bboxes"])
                cube_batch_idx.append(torch.full((cc,), i, dtype=torch.long))

    cube_batch = {
        "img": imgs,
        "cls": torch.cat(cube_cls_list, 0) if cube_cls_list else torch.zeros((0, 1)),
        "bboxes": torch.cat(cube_bboxes_list, 0) if cube_bboxes_list else torch.zeros((0, 5)),
        "batch_idx": torch.cat(cube_batch_idx, 0) if cube_batch_idx else torch.zeros((0,), dtype=torch.long),
    }

    gate_targets = torch.stack([b["has_cubes"] for b in batch], 0)  # (B,)

    return normal_batch, cube_batch, gate_targets


# ---------------------------------------------------------------------------
# 3. Training helpers
# ---------------------------------------------------------------------------

def build_moe_model(base_weights, nc_normal=95, nc_cube=66, device="cuda"):
    from ultralytics.cfg import DEFAULT_CFG_DICT

    print(f"[MoE] Loading base model from {base_weights}")
    base = YOLO(base_weights)
    base_model = base.model

    # Build proper args namespace with all hyperparameters the loss needs
    base_args = dict(base_model.args) if base_model.args else {}
    hyp = {
        **DEFAULT_CFG_DICT,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "angle": 7.5,
        **base_args,
    }
    base_model.args = IterableSimpleNamespace(**hyp)

    moe_model = MoEYOLO(base_model, nc_normal, nc_cube, args=base_model.args)
    moe_model.to(device)
    moe_model.bias_init()  # critical: initializes cls biases so sigmoid ≈ 0.01, prevents "all-background" collapse
    print(f"[MoE] Model created: normal nc={nc_normal}, cube nc={nc_cube}, "
          f"params={sum(p.numel() for p in moe_model.parameters())}")
    return moe_model


def compute_cross_head_weights(n_normal, n_cube):
    total = n_normal + n_cube
    if total == 0:
        return 0.5, 0.5
    return n_normal / total, n_cube / total


def compute_gate_weights(gate_targets):
    pos = gate_targets.sum()
    neg = gate_targets.numel() - pos
    total = pos + neg
    if pos == 0 or neg == 0:
        return torch.ones_like(gate_targets, dtype=torch.float32)
    pos_weight = total / (2 * pos)
    neg_weight = total / (2 * neg)
    return torch.where(gate_targets > 0.5, pos_weight, neg_weight)


def compute_alphas_from_records(records, nc, key="obb_labels"):
    counts = torch.zeros(nc)
    for rec in records:
        labels = rec[key]
        if len(labels) > 0:
            classes = labels[:, 0].astype(int)
            for c in classes:
                if 0 <= c < nc:
                    counts[c] += 1.0
    total = counts.sum()
    if total == 0:
        return None
    freq = counts / total
    inv = 1.0 / (freq.sqrt() + 1e-6)
    median = inv.median()
    alpha = (inv / median).clip(0.1, 10.0)
    if alpha.max() == 0:
        return None
    print(f"[MoE] Class alpha weights: min={alpha.min():.3f}, max={alpha.max():.3f}, "
          f"median={alpha.median():.3f}, zeros={int((counts==0).sum())}")
    return alpha


def setup_losses(moe_model, device, normal_alpha=None, cube_alpha=None, label_smoothing=0.0,
                 balance_per_instance=True):
    """Create E2ELoss instances for normal and cube heads with optional alpha weights."""
    def _make_loss(alpha):
        def _fn(model, **kwargs):
            return BalancedFocalOBBLoss(model, alpha=alpha, label_smoothing=label_smoothing,
                                        balance_per_instance=balance_per_instance, **kwargs)
        return _fn

    normal_loss_model = moe_model.get_loss_model("normal")
    cube_loss_model = moe_model.get_loss_model("cube")

    normal_criterion = E2ELoss(normal_loss_model, loss_fn=_make_loss(normal_alpha))
    cube_criterion = E2ELoss(cube_loss_model, loss_fn=_make_loss(cube_alpha))

    gate_criterion = nn.BCEWithLogitsLoss(reduction="none")

    return normal_criterion, cube_criterion, gate_criterion


def setup_optimizer(moe_model, lr0=0.01, momentum=0.937, weight_decay=0.0005):
    """MuSGD optimizer (YOLO style)."""
    params = [p for p in moe_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr0, momentum=momentum, weight_decay=weight_decay)
    return optimizer


# ---------------------------------------------------------------------------
# 4. Validation
# ---------------------------------------------------------------------------

def validate(moe_model, val_loader, normal_criterion, cube_criterion, gate_criterion, device):
    moe_model.eval()
    total_normal_loss = 0.0
    total_cube_loss = 0.0
    total_gate_loss = 0.0
    gate_correct = 0
    gate_total = 0
    num_batches = 0

    with torch.no_grad():
        for normal_batch, cube_batch, gate_targets in val_loader:
            imgs = normal_batch["img"].to(device).float()
            gate_targets = gate_targets.to(device).view(-1, 1)

            preds = moe_model(imgs)

            # Normal loss
            n_normal = normal_batch["cls"].shape[0]
            n_cube = cube_batch["cls"].shape[0]
            normal_batch_gpu = {
                "img": imgs,
                "cls": normal_batch["cls"].to(device, dtype=torch.float32),
                "bboxes": normal_batch["bboxes"].to(device, dtype=torch.float32),
                "batch_idx": normal_batch["batch_idx"].to(device),
            }
            normal_loss_val, _ = normal_criterion(preds["normal"], normal_batch_gpu)
            total_normal_loss += normal_loss_val.sum().item()

            # Cube loss
            if n_cube > 0:
                cube_batch_gpu = {
                    "img": imgs,
                    "cls": cube_batch["cls"].to(device, dtype=torch.float32),
                    "bboxes": cube_batch["bboxes"].to(device, dtype=torch.float32),
                    "batch_idx": cube_batch["batch_idx"].to(device),
                }
                cube_loss_val, _ = cube_criterion(preds["cube"], cube_batch_gpu)
                cube_loss_sum = cube_loss_val.sum().item()
            else:
                cube_loss_sum = 0.0
            total_cube_loss += cube_loss_sum

            # Gate loss with weighting
            gw = compute_gate_weights(gate_targets)
            raw_gate_loss = gate_criterion(preds["gate_logit"], gate_targets)
            gate_loss = (raw_gate_loss * gw).sum() / gw.sum()
            total_gate_loss += gate_loss.item()

            gate_pred = (preds["gate_logit"].sigmoid() > 0.5).float()
            gate_correct += (gate_pred == gate_targets).sum().item()
            gate_total += gate_targets.shape[0]
            num_batches += 1

    moe_model.train()
    return {
        "normal_loss": total_normal_loss / num_batches,
        "cube_loss": total_cube_loss / num_batches,
        "gate_loss": total_gate_loss / num_batches,
        "gate_acc": gate_correct / gate_total if gate_total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Main training loop
# ---------------------------------------------------------------------------




def main():
    parser = argparse.ArgumentParser(description="MoE YOLO26 OBB Training")
    parser.add_argument("--data", type=str, default="data/coco.yaml", help="Data YAML (coco.yaml if using both COCO + DOTA)")
    parser.add_argument("--dota-data", type=str, default="data/dota.yaml", help="DOTA data YAML (for building combined dataset)")
    parser.add_argument("--weights", type=str, default="models/yolo26m.pt", help="Pretrained YOLO weights (yolo26m, yolo26n-obb, etc.)")
    parser.add_argument("--cube-dir", type=str, default="/mnt/HDD1/Project_Data/classes_full/classes", help="Cube dataset directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--lr", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--device", type=str, default="0", help="GPU device")
    parser.add_argument("--workers", type=int, default=4, help="Data workers")
    parser.add_argument("--project", type=str, default="runs/moe", help="Output directory")
    parser.add_argument("--name", type=str, default="moe_medium", help="Experiment name")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    parser.add_argument("--val-interval", type=int, default=5, help="Validation interval (epochs)")
    parser.add_argument("--cube-p", type=float, default=0.5, help="Cube augmentation probability")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild cached dataset")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing epsilon")
    parser.add_argument("--gamma-start", type=float, default=3.0, help="Initial focal loss gamma")
    parser.add_argument("--gamma-end", type=float, default=1.0, help="Final focal loss gamma")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="LR warmup epochs")
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Gradient clipping max norm")
    parser.add_argument("--no-inst-balance", action="store_true", help="Disable per-instance alpha weighting")
    parser.add_argument("--aug-start-epoch", type=int, default=10,
                        help="Epoch to start ramping up advanced augmentations (mosaic, mixup, HSV, shear)")
    parser.add_argument("--aug-end-epoch", type=int, default=150,
                        help="Epoch at which advanced augmentations reach full strength")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[MoE] Using device: {device}")

    # Build output dir
    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(exist_ok=True)

    # Load data YAMLs
    coco_cfg = yaml.safe_load(open(args.data))
    dota_cfg = yaml.safe_load(open(args.dota_data)) if args.dota_data else None

    # Build combined image list (cached)
    records = build_cached_image_list(coco_cfg, dota_cfg, rebuild=args.rebuild_cache)
    if not records:
        print("[ERROR] No training images found!")
        sys.exit(1)

    # Split train/val
    random.shuffle(records)
    val_split = int(0.05 * len(records))
    train_records = records[val_split:]
    val_records = records[:val_split]
    print(f"[MoE] Train: {len(train_records)}, Val: {len(val_records)}")

    # Cube augmenter — use offset=1000 so cube cls IDs are > normal range,
    # allowing reliable split by class ID even after mosaic/mixup.
    cube_aug = OnTheFlyCubeAugmentation(
        dice_root_dir=args.cube_dir,
        class_offset=1000,  # cube cls → 1000–1065, normal are 0–94
        obb_mode=True,
        p=args.cube_p,
    )
    print(f"[MoE] Cube classes: {len(cube_aug.available_cube_ids)}, p={args.cube_p}")

    # Datasets
    train_ds = MoEDataset(train_records, cube_aug, imgsz=args.imgsz, augment=True,
                          aug_start_epoch=args.aug_start_epoch,
                          aug_end_epoch=args.aug_end_epoch)
    val_ds = MoEDataset(val_records, cube_aug, imgsz=args.imgsz, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=moe_collate,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=moe_collate,
        pin_memory=True,
    )

    # Model
    moe_model = build_moe_model(args.weights, nc_normal=95, nc_cube=66, device=device)

    # Per-class alpha weights from dataset statistics (only for training records)
    print("[MoE] Computing class frequency alpha weights for normal head...")
    normal_alpha = compute_alphas_from_records(train_records, nc=95)
    cube_alpha = None  # cube classes are equally distributed by augmentation
    # Losses with alpha + smoothing + per-instance balancing
    normal_criterion, cube_criterion, gate_criterion = setup_losses(
        moe_model, device,
        normal_alpha=normal_alpha,
        cube_alpha=cube_alpha,
        label_smoothing=args.label_smoothing,
        balance_per_instance=not args.no_inst_balance,
    )

    # Optimiser
    optimizer = setup_optimizer(moe_model, lr0=args.lr)

    # LR scheduler with warmup
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        t = epoch - args.warmup_epochs
        T = max(args.epochs - args.warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * t / T))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume
    start_epoch = 0
    best_gate_acc = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        moe_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_gate_acc = ckpt.get("best_gate_acc", 0.0)
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        print(f"[MoE] Resumed from epoch {start_epoch}")

    # Tracking
    scaler = torch.cuda.amp.GradScaler(enabled=False)  # set True for AMP

    # Training loop
    print(f"[MoE] Starting training: {args.epochs} epochs, batch {args.batch}, lr {args.lr}, "
          f"warmup={args.warmup_epochs}, label_smoothing={args.label_smoothing}, "
          f"gamma={args.gamma_start}→{args.gamma_end}")
    for epoch in range(start_epoch, args.epochs):
        gamma_frac = (epoch - start_epoch) / max(args.epochs - start_epoch - 1, 1)
        current_gamma = args.gamma_start - gamma_frac * (args.gamma_start - args.gamma_end)
        # Update focal loss gamma in both criteria
        for criterion in (normal_criterion, cube_criterion):
            criterion.one2many.bce.gamma = current_gamma
            criterion.one2one.bce.gamma = current_gamma

        train_ds.set_epoch(epoch)
        moe_model.train()
        epoch_start = time.time()
        epoch_normal_loss = 0.0
        epoch_cube_loss = 0.0
        epoch_gate_loss = 0.0
        num_batches = 0

        for normal_batch, cube_batch, gate_targets in train_loader:
            imgs = normal_batch["img"].to(device).float()
            gate_targets = gate_targets.to(device).view(-1, 1)
            n_normal = normal_batch["cls"].shape[0]
            n_cube = cube_batch["cls"].shape[0]

            # Forward
            preds = moe_model(imgs)

            # ---- Normal loss ----
            normal_batch_gpu = {
                "img": imgs,
                "cls": normal_batch["cls"].to(device, dtype=torch.float32),
                "bboxes": normal_batch["bboxes"].to(device, dtype=torch.float32),
                "batch_idx": normal_batch["batch_idx"].to(device),
            }
            normal_loss_val, _ = normal_criterion(preds["normal"], normal_batch_gpu)
            normal_loss_sum = normal_loss_val.sum()

            # ---- Cube loss ----
            if n_cube > 0:
                cube_batch_gpu = {
                    "img": imgs,
                    "cls": cube_batch["cls"].to(device, dtype=torch.float32),
                    "bboxes": cube_batch["bboxes"].to(device, dtype=torch.float32),
                    "batch_idx": cube_batch["batch_idx"].to(device),
                }
                cube_loss_val, _ = cube_criterion(preds["cube"], cube_batch_gpu)
                cube_loss_sum = cube_loss_val.sum()
            else:
                cube_loss_sum = torch.tensor(0.0, device=device)

            # ---- Cross-head balancing ----
            w_normal, w_cube = compute_cross_head_weights(n_normal, n_cube)
            cross_head_loss = w_normal * normal_loss_sum + w_cube * cube_loss_sum

            # ---- Gate loss with per-sample weighting ----
            gw = compute_gate_weights(gate_targets)
            raw_gate_loss = gate_criterion(preds["gate_logit"], gate_targets)  # (B, 1), no reduction
            gate_loss = (raw_gate_loss * gw).sum() / gw.sum()

            # Total loss
            total_loss = cross_head_loss + gate_loss

            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(moe_model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            epoch_normal_loss += normal_loss_sum.item()
            epoch_cube_loss += cube_loss_sum.item()
            epoch_gate_loss += gate_loss.item()
            num_batches += 1

            if num_batches % 500 == 0:
                avg_n = epoch_normal_loss / num_batches
                avg_c = epoch_cube_loss / num_batches
                avg_g = epoch_gate_loss / num_batches
                elapsed = time.time() - epoch_start
                print(f"  [{epoch+1}] batch {num_batches}/{len(train_loader)} | "
                      f"norm={avg_n:.3f} cube={avg_c:.4f} gate={avg_g:.4f} | "
                      f"γ={current_gamma:.2f} | {elapsed:.0f}s", flush=True)

        scheduler.step()

        # Epoch stats
        avg_normal = epoch_normal_loss / num_batches
        avg_cube = epoch_cube_loss / num_batches
        avg_gate = epoch_gate_loss / num_batches
        epoch_time = time.time() - epoch_start

        # Validation
        val_metrics = None
        if (epoch + 1) % args.val_interval == 0 or epoch == start_epoch:
            val_metrics = validate(moe_model, val_loader, normal_criterion, cube_criterion, gate_criterion, device)
            val_str = (f" | val_norm={val_metrics['normal_loss']:.3f} "
                       f"val_cube={val_metrics['cube_loss']:.4f} "
                       f"val_gate={val_metrics['gate_loss']:.4f} "
                       f"gate_acc={val_metrics['gate_acc']:.3f}")
        else:
            val_str = ""

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"norm={avg_normal:.3f} cube={avg_cube:.4f} gate={avg_gate:.4f} | "
              f"γ={current_gamma:.2f} | lr={optimizer.param_groups[0]['lr']:.6f} | "
              f"{epoch_time:.1f}s{val_str}")

        # Save checkpoints
        ckpt = {
            "epoch": epoch,
            "model_state_dict": moe_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_gate_acc": best_gate_acc,
        }
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, out_dir / "weights" / f"epoch_{epoch+1}.pt")

        if val_metrics and val_metrics["gate_acc"] > best_gate_acc:
            best_gate_acc = val_metrics["gate_acc"]
            ckpt["best_gate_acc"] = best_gate_acc
            torch.save(ckpt, out_dir / "weights" / "best_gate.pt")

        torch.save(ckpt, out_dir / "weights" / "last.pt")

    # Save final
    torch.save({
        "epoch": args.epochs - 1,
        "model_state_dict": moe_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }, out_dir / "weights" / "last.pt")

    print(f"[MoE] Training complete. Results in {out_dir}")


if __name__ == "__main__":
    main()
