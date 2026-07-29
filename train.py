#!/usr/bin/env python3
"""
Train YOLO26 OBB on COCO + DOTAv1 + cubes.

Four architectures via --arch:
  standard  Delegates to ultralytics' native trainer (DetectionTrainer/OBBTrainer).
            Good for baselines and ablations. Uses a single dataset source.
  unified   Single OBB26 head predicting 161 classes (COCO 0-79, DOTA 80-94, cubes 95-160).
            The simplest fusion: one model, one loss, one forward pass.
            Starts from COCO-pretrained YOLO26; backbone is reused, head is replaced.
  moe       Dual OBB26 heads (normal 95 cls, cube 66 cls) + a learned gate conv.
            Each head specialises; the gate routes objects per-image.
            More parameters, more flexible, but harder to train.
  fused     Dual-backbone model: yolo26n (COCO AABB) + yolo26s-obb (DOTA OBB).
            Features are concatenated per-scale, fused via 1x1 convs, then fed
            to a single OBB26 head (161 cls).  Staged 5-phase schedule via
            model.set_phase().  Most robust option when unified drifts.

Why separate training loops instead of forwarding dispatching on arch?
  Each arch returns different outputs from model() and consumes different targets:
  - unified/fused:  model(imgs) → single pred dict → one E2ELoss
  - moe:            model(imgs) → {"normal": ..., "cube": ..., "gate_logit": ...}
                    → separate losses for each head + BCE gate loss
  A unified fn would be full of conditionals; three explicit branches are clearer.

Why MoEDataset instead of ultralytics' built-in dataset?
  We need (a) joint COCO + DOTA image interleaving, (b) on-the-fly cubification
  that applies BEFORE mosaic/mixup, (c) scheduled augmentation strength ramp.
  Ultralytics' dataset doesn't support any of these.

Why focal gamma + weight decay cosine annealing?
  High gamma (3.0) early in training focuses on hard examples; low gamma (1.0)
  later is closer to standard CE.  WD annealing prevents overfitting early when
  augmented dataset is small, then relaxes to let the model fit fine details.
  Cosine shape matches the LR schedule for consistency.
"""

import argparse
import copy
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
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="Unable to import Axes3D")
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
from models.moe_model import SingleHeadOBB, MoEYOLO, LossModel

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
        print(f"COCO: {count} images with labels")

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
        print(f"DOTA: {count} images with labels")

    print(f"Total: {len(records)} images")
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
        print(f"Loading cached records from {cache_path}...", end="", flush=True)
        t0 = time.time()
        with open(cache_path, "rb") as f:
            records = pickle.load(f)
        print(f"\rLoaded {len(records)} cached records ({time.time()-t0:.1f}s)")
        return records

    print(f"\rBuilding joint COCO+DOTAv1 records (cache miss)...")
    records = build_image_list(coco_cfg, dota_cfg)
    t0 = time.time()
    with open(cache_path, "wb") as f:
        pickle.dump(records, f)
    print(f"Cached {len(records)} records to {cache_path} ({time.time()-t0:.1f}s)")
    return records


# ---------------------------------------------------------------------------
# 2. MoE Dataset
# ---------------------------------------------------------------------------

class MoEDataset(Dataset):
    """Yields augmented image + labels. Mode ``unified`` returns single cls/bboxes
    (0–160); mode ``moe`` splits into normal (0–94) and cube (0–65 after shift).

    Augmentation pipeline (when *augment=True*):

       cube_aug → [Mosaic] → [MixUp] → RandomPerspective → HSV → flip
                ↑                             ↑
          per-image base              replaces manual letterbox

    Probabilities ramp linearly from 0 at *aug_start_epoch* to
    full values at *aug_end_epoch* — call ``set_epoch(epoch)`` each epoch.
    """

    def __init__(self, records, cube_aug, imgsz=640, augment=True,
                 aug_start_epoch=10, aug_end_epoch=150, mode="unified",
                 cube_p_start=0.0, cube_p_end=0.75):
        self.records = records
        self.cube_aug = cube_aug
        self.imgsz = imgsz
        self.augment = augment
        self.aug_start_epoch = aug_start_epoch
        self.aug_end_epoch = aug_end_epoch
        self.mode = mode
        self.epoch = 0
        self._pf = 0.0
        self._cube_p_start = cube_p_start
        self._cube_p_end = cube_p_end

    def set_epoch(self, epoch):
        """Update epoch — recomputes augmentation probabilities and cube_p ramp.

        Why a ramp?  Early epochs: weak augmentation lets the model learn basic
        COCO/DOTA OBB before being exposed to composited characters and aggressive
        transforms.  Late epochs: full augmentation maximises generalisation.

        _pf is the linear interpolation factor [0, 1] over the augmentation window.
        It controls:
          - Mosaic probability     (pf × 0.75)
          - MixUp probability      (pf × 0.5)
          - Perspective translate  (pf × 0.1)
          - Perspective scale      (pf × 0.4)
          - HSV jitter             (pf × [h_gain, s_gain, v_gain])
          - Cube aug probability   (0.33 + pf × 0.42)
        """
        self.epoch = epoch
        if epoch <= self.aug_start_epoch:
            self._pf = 0.0
        elif epoch >= self.aug_end_epoch:
            self._pf = 1.0
        else:
            self._pf = (epoch - self.aug_start_epoch) / (self.aug_end_epoch - self.aug_start_epoch)
        # Cube p ramps from _cube_p_start to _cube_p_end over the augmentation window.
        # When start=0.0 the model sees no cubes early on (pure COCO/DOTA baseline);
        # when start=0.33 some cubes appear even in early epochs.
        self.cube_aug.p = self._cube_p_start + self._pf * (self._cube_p_end - self._cube_p_start)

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
        # Cubification happens BEFORE geometric transforms (mosaic, perspective, flip).
        # This is intentional: composited characters undergo the same spatial distortions
        # as real objects, making the cube classifier robust to scale/rotation/position.
        # The cube_aug.p is ramped 0.33→0.75 via set_epoch() over the augmentation window.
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

        if self.mode in ("unified", "fused"):
            bboxes = self._to_xywhr(labels9) if len(labels9) > 0 else np.empty((0, 5), dtype=np.float32)
            cls = labels9[:, 0:1].copy() if len(labels9) > 0 else np.empty((0, 1), dtype=np.float32)
            return {
                "img": img_tensor,
                "cls": torch.from_numpy(cls),
                "bboxes": torch.from_numpy(bboxes),
                "im_file": rec["im_file"],
            }
        else:  # moe — split normal (0–94) vs cube (95–160 → 0–65)
            CUBE_OFFSET = 95
            if len(labels9) > 0:
                cube_mask = labels9[:, 0] >= CUBE_OFFSET
                normal_9 = labels9[~cube_mask]
                cube_9 = labels9[cube_mask].copy()
                if len(cube_9) > 0:
                    cube_9[:, 0] -= CUBE_OFFSET
            else:
                normal_9 = np.empty((0, 9), dtype=np.float32)
                cube_9 = np.empty((0, 9), dtype=np.float32)
            has_cubes = len(cube_9) > 0
            normal_bboxes = self._to_xywhr(normal_9) if len(normal_9) > 0 else np.empty((0, 5), dtype=np.float32)
            normal_cls = normal_9[:, 0:1].copy() if len(normal_9) > 0 else np.empty((0, 1), dtype=np.float32)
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
        pre_clip_areas = np.array([_poly_area(p) for p in new_corners], dtype=np.float32)

        # Clip to image bounds before final area check
        new_corners[:, :, 0] = new_corners[:, :, 0].clip(0, target - 1)
        new_corners[:, :, 1] = new_corners[:, :, 1].clip(0, target - 1)

        post_clip_areas = np.array([_poly_area(p) for p in new_corners], dtype=np.float32)

        # Keep if at least 20% of polygon remains inside the image after clipping
        area_ok = post_clip_areas / (pre_clip_areas + 1e-16) > 0.2
        area_ok &= post_clip_areas / (old_areas + 1e-16) > 0.02

        xs = new_corners[:, :, 0]
        ys = new_corners[:, :, 1]
        wh_ok = (xs.max(1) - xs.min(1) > 2) & (ys.max(1) - ys.min(1) > 2)

        keep = area_ok & wh_ok

        labels9 = labels9[keep].copy()
        new_corners = new_corners[keep]

        if len(labels9) > 0:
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


def _unified_collate(batch):
    imgs = torch.stack([b["img"] for b in batch], 0)
    cls_list, bboxes_list, batch_idx = [], [], []
    for i, b in enumerate(batch):
        nc = b["cls"].shape[0]
        if nc > 0:
            cls_list.append(b["cls"])
            bboxes_list.append(b["bboxes"])
            batch_idx.append(torch.full((nc,), i, dtype=torch.long))
    return {
        "img": imgs,
        "cls": torch.cat(cls_list, 0) if cls_list else torch.zeros((0, 1)),
        "bboxes": torch.cat(bboxes_list, 0) if bboxes_list else torch.zeros((0, 5)),
        "batch_idx": torch.cat(batch_idx, 0) if batch_idx else torch.zeros((0,), dtype=torch.long),
    }


def _moe_collate(batch):
    imgs = torch.stack([b["img"] for b in batch], 0)
    normal_cls_list, normal_bboxes_list, normal_batch_idx = [], [], []
    cube_cls_list, cube_bboxes_list, cube_batch_idx = [], [], []
    for i, b in enumerate(batch):
        nc = b["normal_cls"].shape[0]
        if nc > 0:
            normal_cls_list.append(b["normal_cls"])
            normal_bboxes_list.append(b["normal_bboxes"])
            normal_batch_idx.append(torch.full((nc,), i, dtype=torch.long))
        if b["has_cubes"].item() > 0.5:
            cc = b["cube_cls"].shape[0]
            if cc > 0:
                cube_cls_list.append(b["cube_cls"])
                cube_bboxes_list.append(b["cube_bboxes"])
                cube_batch_idx.append(torch.full((cc,), i, dtype=torch.long))
    normal_batch = {
        "img": imgs,
        "cls": torch.cat(normal_cls_list, 0) if normal_cls_list else torch.zeros((0, 1)),
        "bboxes": torch.cat(normal_bboxes_list, 0) if normal_bboxes_list else torch.zeros((0, 5)),
        "batch_idx": torch.cat(normal_batch_idx, 0) if normal_batch_idx else torch.zeros((0,), dtype=torch.long),
    }
    cube_batch = {
        "img": imgs,
        "cls": torch.cat(cube_cls_list, 0) if cube_cls_list else torch.zeros((0, 1)),
        "bboxes": torch.cat(cube_bboxes_list, 0) if cube_bboxes_list else torch.zeros((0, 5)),
        "batch_idx": torch.cat(cube_batch_idx, 0) if cube_batch_idx else torch.zeros((0,), dtype=torch.long),
    }
    gate_targets = torch.stack([b["has_cubes"] for b in batch], 0)
    return normal_batch, cube_batch, gate_targets


COLLATE_FN_MAP = {"unified": _unified_collate, "moe": _moe_collate, "fused": _unified_collate}


def make_collate(mode):
    return COLLATE_FN_MAP[mode]


# ---------------------------------------------------------------------------
# 3. Training helpers
# ---------------------------------------------------------------------------

def build_model(base_weights, nc=161, device="cuda", angle_weight=5.0):
    """Build the unified SingleHeadOBB model from pretrained YOLO26 weights.

    Strategy: load COCO-pretrained detect weights, discard the original head,
    and attach a fresh OBB26 head with nc=161.  The backbone + neck weights
    are reused; the new head receives partial weight transfer where shapes
    match (cv2/cv3/cv4 convs).  This gives us a warm-started backbone without
    needing OBB-pretrained weights.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT

    print(f"Loading base model from {base_weights}")
    base = YOLO(base_weights)
    base_model = base.model

    base_args = dict(base_model.args) if base_model.args else {}
    hyp = {
        **DEFAULT_CFG_DICT,
        "box": 7.5,
        "cls": 1.0,
        "dfl": 1.5,
        "angle": angle_weight,
        **base_args,
    }
    base_model.args = IterableSimpleNamespace(**hyp)

    model = SingleHeadOBB(base_model, nc=nc, args=base_model.args)
    model.to(device)
    model.bias_init()
    print(f"Model created: nc={nc}, params={sum(p.numel() for p in model.parameters())}")
    return model


def build_moe_model(base_weights, nc_normal=95, nc_cube=66, device="cuda", angle_weight=5.0):
    """Build the MoE dual-head model from pretrained YOLO26 weights.

    Same backbone-reuse strategy as build_model, but attaches TWO OBB26 heads
    (normal + cube) plus gate convs.  Each head receives partial weight transfer
    from the original head.  The gate is randomly initialised — there is no
    pretrained gate to transfer from.

    The two heads are independent: they have separate cv2/cv3/cv4 convs and
    separate classification/regression branches.  The gate is a lightweight
    per-scale conv that learns which head is more confident for a given object.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT

    print(f"Loading base model from {base_weights}")
    base = YOLO(base_weights)
    base_model = base.model
    base_args = dict(base_model.args) if base_model.args else {}
    hyp = {**DEFAULT_CFG_DICT, "box": 7.5, "cls": 1.0, "dfl": 1.5, "angle": angle_weight, **base_args}
    base_model.args = IterableSimpleNamespace(**hyp)

    model = MoEYOLO(base_model, nc_normal, nc_cube, args=base_model.args)
    model.to(device)
    model.bias_init()
    print(f"MoE model created: normal nc={nc_normal}, cube nc={nc_cube}, "
          f"params={sum(p.numel() for p in model.parameters())}")
    return model


def build_fused_model(coco_weights, dota_weights, nc=161, device="cuda", angle_weight=5.0):
    """Build the dual-backbone FusedYOLO from yolo26n (COCO) + yolo26s-obb (DOTA).

    Strategy: load both pretrained backbones, concatenate their per-scale
    features, fuse with 1x1 convs, and attach a unified OBB26 head with
    nc=161.  Head weights are initialised via mixed transfer:
    COCO 80-cls slots (0-79) expanded from nano detect head,
    DOTA 15-cls slots (80-94) copied from OBB head,
    Cube 66-cls slots (95-160) bias-initialised.
    """
    from models.fused_model import FusedYOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.utils import IterableSimpleNamespace
    hyp = {**DEFAULT_CFG_DICT, "box": 7.5, "cls": 1.0, "dfl": 1.5, "angle": angle_weight}
    model = FusedYOLO(coco_weights, dota_weights, nc=nc, args=IterableSimpleNamespace(**hyp))
    model.to(device)
    print(f"FusedYOLO created: nc={nc}, params={sum(p.numel() for p in model.parameters())}")
    return model


def compute_alphas_from_records(records, nc, key="obb_labels",
                                 cube_start=95, cube_end=161,
                                 cube_est_instances_per_image=2.0,
                                 num_cube_classes=66):
    """Compute per-class alpha weights with 1/sqrt(freq), median-normalised.
    
    Cube classes (95-160) are composited on-the-fly and don't appear in raw
    records, so we estimate their frequency from the augmentation parameters
    to avoid them getting maxed-out alpha weights.
    """
    counts = torch.zeros(nc)
    for rec in records:
        labels = rec[key]
        if len(labels) > 0:
            classes = labels[:, 0].astype(int)
            for c in classes:
                if 0 <= c < nc and c < cube_start:
                    counts[c] += 1.0

    n_images = len(records)
    est_cube_total = n_images * cube_est_instances_per_image
    per_cube_est = est_cube_total / max(num_cube_classes, 1)
    for c in range(cube_start, min(cube_end, nc)):
        counts[c] = per_cube_est

    total = counts.sum()
    if total == 0:
        return None
    freq = counts / total
    inv = 1.0 / (freq.sqrt() + 1e-6)
    median = inv.median()
    alpha = (inv / median).clip(0.1, 10.0)
    if alpha.max() == 0:
        return None
    print(f"Class alpha weights: min={alpha.min():.3f}, max={alpha.max():.3f}, "
          f"median={alpha.median():.3f}, zeros={int((counts==0).sum())}")
    print(f"  Cube class alpha range: [{alpha[cube_start:cube_end].min():.3f}, "
          f"{alpha[cube_start:cube_end].max():.3f}]")
    return alpha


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


def setup_losses(arch, model, device, alpha=None, label_smoothing=0.0, balance_per_instance=True):
    """Create criterion(s). For unified → single E2ELoss. For moe → dual + gate.

    Why per-class alpha weights?
      Class imbalance is extreme: COCO has 80 common classes, DOTA has 15,
      cubes have 66 — but frequencies vary by orders of magnitude (person vs
      cube "W_W").  Alpha = 1/sqrt(freq) gives rare classes higher weight
      without over-suppressing frequent ones.

    Why instance-level balancing (balance_per_instance)?
      Without it, images with many objects dominate the loss.  Instance
      balancing normalises each class's contribution by its instance count
      so each class has equal total influence per batch.

    Why split alpha for MoE?
      The normal head sees only classes 0-94; its alpha should only reflect
      those frequencies.  The cube head sees only 0-65 (shifted); it gets
      the tail of the alpha vector.  Since cubes have roughly uniform
      frequency, cube_alpha is effectively flat.
    """
    def _make_loss(alpha):
        def _fn(model, **kwargs):
            return BalancedFocalOBBLoss(model, alpha=alpha, label_smoothing=label_smoothing,
                                        balance_per_instance=balance_per_instance, **kwargs)
        return _fn

    if arch in ("unified", "fused"):
        loss_model = LossModel(model.head, model.stride, model.args)
        criterion = E2ELoss(loss_model, loss_fn=_make_loss(alpha))
        return criterion, None, None
    else:
        normal_loss_model = model.get_loss_model("normal")
        cube_loss_model = model.get_loss_model("cube")
        normal_alpha = alpha[:95] if alpha is not None else None
        cube_alpha = alpha[95:] if alpha is not None else None
        normal_criterion = E2ELoss(normal_loss_model, loss_fn=_make_loss(normal_alpha))
        cube_criterion = E2ELoss(cube_loss_model, loss_fn=_make_loss(cube_alpha))
        gate_criterion = nn.BCEWithLogitsLoss(reduction="none")
        return normal_criterion, cube_criterion, gate_criterion


def setup_optimizer(model, lr0=0.01, momentum=0.937, weight_decay=0.0005, backbone_lr_scale=0.1):
    """MuSGD optimizer with differential LR for backbone vs head.
    
    For fused model (detected via FusedYOLO param_groups_for_optimizer):
      uses 8 param groups (head/fusion/dota/coco each split decay/no-decay).
    For unified/MoE:    
      Backbone (pretrained YOLO features) gets a lower LR to prevent
      catastrophic drift when unfrozen.  Head (randomly initialised + 
      partial COCO transfer) gets the full LR for faster convergence.
    Weight decay is applied only to conv weights, not bias/BN.
    """
    if hasattr(model, "param_groups_for_optimizer"):
        param_groups = model.param_groups_for_optimizer(lr0=lr0, momentum=momentum,
                                                        weight_decay=weight_decay,
                                                        backbone_lr_scale=backbone_lr_scale)
        optimizer = torch.optim.SGD(param_groups, lr=lr0, momentum=momentum)
        return optimizer
    head_decay, head_no_decay = [], []
    backbone_decay, backbone_no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_backbone = name.startswith("model.")
        if p.ndim == 1 or "bias" in name:
            if is_backbone:
                backbone_no_decay.append(p)
            else:
                head_no_decay.append(p)
        else:
            if is_backbone:
                backbone_decay.append(p)
            else:
                head_decay.append(p)
    param_groups = [
        {"params": head_no_decay, "weight_decay": 0.0},
        {"params": head_decay, "weight_decay": weight_decay},
        {"params": backbone_no_decay, "weight_decay": 0.0, "lr": lr0 * backbone_lr_scale},
        {"params": backbone_decay, "weight_decay": weight_decay, "lr": lr0 * backbone_lr_scale},
    ]
    optimizer = torch.optim.SGD(param_groups, lr=lr0, momentum=momentum)
    return optimizer


# ---------------------------------------------------------------------------
# 4. Validation
# ---------------------------------------------------------------------------

def validate(arch, model, val_loader, normal_criterion, cube_criterion, gate_criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        if arch in ("unified", "fused"):
            total_det = 0
            total_det_50 = 0
            total_det_75 = 0
            total_det_90 = 0
            total_images = 0
            total_maxconf = 0.0
            for batch in val_loader:
                imgs = batch["img"].to(device).float()
                batch_gpu = {
                    "img": imgs,
                    "cls": batch["cls"].to(device, dtype=torch.float32),
                    "bboxes": batch["bboxes"].to(device, dtype=torch.float32),
                    "batch_idx": batch["batch_idx"].to(device),
                }
                preds = model(imgs)
                loss_val, _ = normal_criterion(preds, batch_gpu)
                total_loss += loss_val.sum().item()
                num_batches += 1

                batch_n = imgs.shape[0]
                total_images += batch_n
                # preds[0] is (B, 300, 7): [x, y, w, h, angle, cls_id, score]
                if isinstance(preds, (tuple, list)) and len(preds) > 0 and isinstance(preds[0], torch.Tensor):
                    decoded = preds[0]  # (B, 300, 7)
                    scores = decoded[:, :, 6].sigmoid()  # (B, 300) — apply sigmoid to logits
                    max_scores, _ = scores.max(dim=-1)  # (B,)
                    total_maxconf += max_scores.sum().item()
                    total_det += (scores > 0.25).sum().item()
                    total_det_50 += (scores > 0.50).sum().item()
                    total_det_75 += (scores > 0.75).sum().item()
                    total_det_90 += (scores > 0.90).sum().item()

            det_per_img = total_det / max(total_images, 1)
            det_per_img_50 = total_det_50 / max(total_images, 1)
            det_per_img_75 = total_det_75 / max(total_images, 1)
            det_per_img_90 = total_det_90 / max(total_images, 1)
            mean_maxconf = total_maxconf / max(total_images, 1)
            return {"loss": total_loss / num_batches, "det_per_img": det_per_img, "det_per_img_50": det_per_img_50, "det_per_img_75": det_per_img_75, "det_per_img_90": det_per_img_90, "mean_maxconf": mean_maxconf}
        else:  # moe
            total_normal_loss = 0.0
            total_cube_loss = 0.0
            total_gate_loss = 0.0
            gate_correct = 0
            gate_total = 0
            for normal_batch, cube_batch, gate_targets in val_loader:
                imgs = normal_batch["img"].to(device).float()
                gate_targets = gate_targets.to(device).view(-1, 1)
                preds = model(imgs)

                normal_batch_gpu = {
                    "img": imgs,
                    "cls": normal_batch["cls"].to(device, dtype=torch.float32),
                    "bboxes": normal_batch["bboxes"].to(device, dtype=torch.float32),
                    "batch_idx": normal_batch["batch_idx"].to(device),
                }
                normal_loss_val, _ = normal_criterion(preds["normal"], normal_batch_gpu)
                total_normal_loss += normal_loss_val.sum().item()

                n_cube = cube_batch["cls"].shape[0]
                if n_cube > 0:
                    cube_batch_gpu = {
                        "img": imgs,
                        "cls": cube_batch["cls"].to(device, dtype=torch.float32),
                        "bboxes": cube_batch["bboxes"].to(device, dtype=torch.float32),
                        "batch_idx": cube_batch["batch_idx"].to(device),
                    }
                    cube_loss_val, _ = cube_criterion(preds["cube"], cube_batch_gpu)
                    total_cube_loss += cube_loss_val.sum().item()

                gw = compute_gate_weights(gate_targets)
                raw_gate_loss = gate_criterion(preds["gate_logit"], gate_targets)
                gate_loss = (raw_gate_loss * gw).sum() / gw.sum()
                total_gate_loss += gate_loss.item()

                gate_pred = (preds["gate_logit"].sigmoid() > 0.5).float()
                gate_correct += (gate_pred == gate_targets).sum().item()
                gate_total += gate_targets.shape[0]
                num_batches += 1

            model.train()
            return {
                "normal_loss": total_normal_loss / num_batches,
                "cube_loss": total_cube_loss / num_batches,
                "gate_loss": total_gate_loss / num_batches,
                "gate_acc": gate_correct / gate_total if gate_total > 0 else 0.0,
            }


# ---------------------------------------------------------------------------
# 5. Standard ultralytics training (--arch standard)
# ---------------------------------------------------------------------------

def _detect_annotation_format(ann_path):
    ap = Path(ann_path)
    if ap.suffix == ".json" and ap.exists():
        return "coco"
    if ap.suffix == "" and ap.exists() and ap.is_dir():
        return "dota"
    json_path = ap.parent / f"instances_{ap.name}.json"
    if json_path.exists():
        return "coco"
    dota_dir = ap / "version1.0" if ap.exists() else None
    if dota_dir and dota_dir.exists():
        return "dota"
    ap_parent = ap.parent / "annotations"
    if (ap_parent / f"instances_{ap.name}.json").exists():
        return "coco"
    if (ap_parent / "version1.0").exists():
        return "dota"
    return None


def _get_annotation_path(img_path):
    img_dir = Path(img_path)
    coco_path = img_dir.parent / "annotations" / f"instances_{img_dir.name}.json"
    if coco_path.exists():
        return str(coco_path), "coco"
    dota_path = img_dir.parent / "annotations" / "version1.0"
    if dota_path.exists():
        return str(dota_path), "dota"
    return None, None


def _inject_labels(dataset, ann_path, fmt, use_obb=False):
    if fmt == "coco":
        inject_coco_labels(dataset, ann_path, use_obb=use_obb)
    elif fmt == "dota":
        inject_dota_labels(dataset, ann_path)
    from datasets.coco_loader import rewrite_cache
    rewrite_cache(dataset)


def train_standard(args):
    """Standard ultralytics YOLO training (detect or obb), optionally with cube aug."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.models.yolo.obb.train import OBBTrainer

    use_obb = args.task == "obb"
    models_dir = Path(__file__).parent / "models"

    if args.pretrained:
        weight_path = models_dir / f"{args.model}.pt"
        if not weight_path.exists():
            weight_path = args.model
    else:
        weight_path = None

    print(f"Arch: standard | model={args.model} task={args.task}")
    print(f"Weights: {weight_path or 'from scratch'}")
    print(f"Data: {args.data} | epochs={args.epochs} batch={args.batch} lr={args.lr}")

    data_cfg = yaml.safe_load(open(args.data))
    data_root = Path(data_cfg.get("path", "."))
    for split in ("train", "val"):
        img_dir = data_root / data_cfg[split]
        ann_path, ann_fmt = _get_annotation_path(str(img_dir))
        cache_path = img_dir.with_suffix(".cache")
        if ann_fmt == "coco":
            from datasets.coco_loader import build_coco_cache
            build_coco_cache(str(cache_path), str(img_dir), str(ann_path),
                             prefix=f"{split}: ", use_obb=use_obb)
        elif ann_fmt == "dota":
            from datasets.dota_loader import build_dota_cache
            build_dota_cache(str(cache_path), str(img_dir), str(ann_path),
                             prefix=f"{split}: ")

    model = YOLO(weight_path) if weight_path else YOLO(args.model + ".yaml")
    TrainerClass = OBBTrainer if use_obb else DetectionTrainer

    orig_build_dataset = TrainerClass.build_dataset

    cube_aug = None
    if args.cube_dir:
        from datasets.cube_augmenter import OnTheFlyCubeAugmentation
        from datasets.cube_dataset import wrap_dataset_with_cubes
        cube_aug = OnTheFlyCubeAugmentation(
            dice_root_dir=args.cube_dir,
            class_offset=args.class_offset,
            obb_mode=use_obb,
        )

    def patched_build_dataset(self, img_path, mode="train", batch=None):
        ds = orig_build_dataset(self, img_path, mode, batch)
        ann_path, ann_fmt = _get_annotation_path(img_path)
        if ann_fmt:
            _inject_labels(ds, ann_path, ann_fmt, use_obb=use_obb)
        if cube_aug is not None:
            ds = wrap_dataset_with_cubes(ds, cube_aug)
        return ds

    TrainerClass.build_dataset = patched_build_dataset

    try:
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            lr0=args.lr,
            optimizer="MuSGD",
            resume=args.resume,
            project=args.project,
            name=args.name,
            freeze=args.freeze,
            patience=args.patience,
            amp=True,
            task=args.task,
        )
    finally:
        TrainerClass.build_dataset = orig_build_dataset

    print(f"\nTraining complete. Best model saved in {results.save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26 — standard, unified (161 cls), or MoE (dual head + gate)")
    parser.add_argument("--arch", type=str, default="unified",
                        choices=["standard", "unified", "moe", "fused"],
                        help="standard: ultralytics YOLO; unified: single head 161 cls; moe: dual head + gate; fused: dual-backbone yolo26n+yolo26s-obb")
    # Standard-only args
    parser.add_argument("--model", type=str, default="yolo26m",
                        help="Model size for --arch standard (e.g. yolo26m, yolo26m-obb)")
    parser.add_argument("--task", type=str, default="obb", choices=["detect", "obb"],
                        help="Task type for --arch standard")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD momentum")
    parser.add_argument("--pretrained", action="store_true", default=True,
                        help="Start from pretrained weights (standard mode)")
    parser.add_argument("--freeze", type=int, default=0,
                        help="Freeze first N backbone layers (standard mode)")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (standard mode)")
    parser.add_argument("--class-offset", type=int, default=80,
                        help="Cube class offset for --arch standard")
    parser.add_argument("--debug-pipeline", action="store_true",
                        help="Run pipeline debug on one image and exit (standard mode)")
    # Common args
    parser.add_argument("--data", type=str, default="data/coco.yaml",
                        help="COCO-style data config (used by all archs)")
    # Unified/MoE-only args
    parser.add_argument("--dota-data", type=str, default="data/dota.yaml")
    parser.add_argument("--weights", type=str, default="models/yolo26m.pt")
    parser.add_argument("--weights2", type=str, default="models/yolo26s-obb.pt",
                        help="DOTA backbone weights for --arch fused (yolo26s pretrained on DOTA OBB)")
    parser.add_argument("--cube-dir", type=str, default="/mnt/HDD1/Project_Data/classes_full/classes")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd-start", type=float, default=0.0002, help="Initial weight decay")
    parser.add_argument("--wd-end", type=float, default=0.0, help="Final weight decay (cos anneal)")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=str, default="runs/moe")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--cube-p", type=float, default=0.5)
    parser.add_argument("--cube-p-start", type=float, default=0.33,
                        help="Cube aug probability at epoch 0 (ramp start)")
    parser.add_argument("--cube-p-end", type=float, default=0.75,
                        help="Cube aug probability at final epoch (ramp end)")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--gamma-start", type=float, default=1.5)
    parser.add_argument("--gamma-end", type=float, default=0.5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-inst-balance", action="store_true")
    parser.add_argument("--aug-start-epoch", type=int, default=5)
    parser.add_argument("--aug-end-epoch", type=int, default=160)
    parser.add_argument("--accumulate", type=int, default=2,
                        help="Gradient accumulation steps (effective batch = batch * accumulate)")
    parser.add_argument("--angle-weight", type=float, default=5.0,
                        help="Angle loss weight (default 5.0, was 10.0)")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=10,
                        help="Freeze backbone for first N epochs so head can catch up")
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1,
                        help="Backbone LR = head LR × this scale (default 0.1)")
    parser.add_argument("--max-vram", type=float, default=10.0,
                        help="Max VRAM in GB (fraction of total GPU memory)")
    parser.add_argument("--balance-sampling", action="store_true",
                        help="Use weighted random sampler to balance class frequencies")
    parser.add_argument("--subset", type=float, default=1.0,
                        help="Fraction of training data to use for quick HPO (0.01-1.0)")
    parser.add_argument("--early-stop", action="store_true",
                        help="Stop when train+val loss increase for 3 consecutive validation epochs")
    parser.add_argument("--schedule", type=str, default="standard",
                        choices=["standard", "freeze5_head5"],
                        help="Training schedule: standard (freeze N epochs then all) or freeze5_head5 (5 frozen, 5 head-only, then all)")
    args = parser.parse_args()

    import torch.multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | arch={args.arch}")

    if device.type == "cuda" and args.max_vram > 0:
        total_mem = torch.cuda.get_device_properties(device).total_memory / 1e9
        fraction = min(args.max_vram / total_mem, 1.0)
        torch.cuda.set_per_process_memory_fraction(fraction)
        print(f"VRAM limit: {args.max_vram:.1f}GB / {total_mem:.1f}GB ({fraction*100:.0f}%)")

    if args.arch == "standard":
        train_standard(args)
        return


    if args.name is None:
        args.name = f"{args.arch}_v1"
    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(exist_ok=True)

    coco_cfg = yaml.safe_load(open(args.data))
    dota_cfg = yaml.safe_load(open(args.dota_data)) if args.dota_data else None
    records = build_cached_image_list(coco_cfg, dota_cfg, rebuild=args.rebuild_cache)
    if not records:
        print("[ERROR] No training images found!")
        sys.exit(1)

    val_split = int(0.05 * len(records))
    val_records = records[:val_split]
    train_records = records[val_split:]
    if args.subset < 1.0:
        subset_n = max(int(len(train_records) * args.subset), 100)
        train_records = train_records[:subset_n]
        print(f"Subset mode: {args.subset*100:.0f}% → {subset_n} train images")
    print(f"Train: {len(train_records)}, Val: {len(val_records)}")

    cube_aug = OnTheFlyCubeAugmentation(
        dice_root_dir=args.cube_dir, class_offset=95, obb_mode=True, p=args.cube_p,
    )
    print(f"Cube classes: {len(cube_aug.available_cube_ids)}, p={args.cube_p}")

    # Datasets + loaders
    collate_fn = make_collate(args.arch)
    train_ds = MoEDataset(train_records, cube_aug, imgsz=args.imgsz, augment=True,
                          aug_start_epoch=args.aug_start_epoch,
                          aug_end_epoch=args.aug_end_epoch, mode=args.arch,
                          cube_p_start=args.cube_p_start, cube_p_end=args.cube_p_end)
    val_ds = MoEDataset(val_records, cube_aug, imgsz=args.imgsz, augment=False, mode=args.arch)

    sampler = None
    if args.balance_sampling:
        from torch.utils.data import WeightedRandomSampler
        cls_counts = {}
        for rec in train_records:
            labels = rec["obb_labels"]
            if len(labels) > 0:
                for c in set(labels[:, 0].astype(int)):
                    if 0 <= c < 95:
                        cls_counts[c] = cls_counts.get(c, 0) + 1
        max_count = max(cls_counts.values()) if cls_counts else 1
        cls_weight = {c: max_count / v for c, v in cls_counts.items()}
        img_weights = []
        for rec in train_records:
            labels = rec["obb_labels"]
            if len(labels) > 0:
                classes = set(labels[:, 0].astype(int))
                w = max(cls_weight.get(c, 1.0) for c in classes if 0 <= c < 95)
            else:
                w = 0.001
            img_weights.append(w)
        sampler = WeightedRandomSampler(img_weights, len(train_records), replacement=True)
        print(f"Balanced sampling: weights min={min(img_weights):.4f} max={max(img_weights):.4f}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=(sampler is None),
        sampler=sampler, num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=True,
    )

    # Model
    if args.arch == "unified":
        model = build_model(args.weights, nc=161, device=device, angle_weight=args.angle_weight)
    elif args.arch == "fused":
        model = build_fused_model(args.weights, args.weights2, nc=161, device=device, angle_weight=args.angle_weight)
    else:
        model = build_moe_model(args.weights, nc_normal=95, nc_cube=66, device=device, angle_weight=args.angle_weight)

    # Alphas + criterion
    alpha = compute_alphas_from_records(train_records, nc=161)
    normal_criterion, cube_criterion, gate_criterion = setup_losses(
        args.arch, model, device, alpha=alpha,
        label_smoothing=args.label_smoothing,
        balance_per_instance=not args.no_inst_balance,
    )

    # Optimiser
    backbone_lr_scale_actual = args.backbone_lr_scale
    optimizer = setup_optimizer(model, lr0=args.lr, momentum=args.momentum,
                                weight_decay=args.wd_start,
                                backbone_lr_scale=backbone_lr_scale_actual)

    # FP32 training — AMP (FP16) causes binary_cross_entropy_with_logits overflow:
    # exp(50) exceeds FP16 max (65504) when logits saturate after backbone unfreeze,
    # producing Inf/NaN loss.  FP32 has ample range (3.4e38) for the [-50, 50] clamp.

    # LR: per-batch linear warmup (1e-5 → args.lr) over warmup_epochs,
    # then per-epoch cosine decay.  WD warmup stays per-epoch (set below).
    steps_per_epoch = len(train_loader)
    warmup_steps = args.warmup_epochs * steps_per_epoch
    global_step = 0

    # Resume
    start_epoch = 0
    best_val_loss = float("inf")
    best_gate_acc = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and len(ckpt["optimizer_state_dict"]["param_groups"]) == len(optimizer.param_groups):
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        else:
            print("  Optimizer groups changed — using fresh optimizer state")
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_gate_acc = ckpt.get("best_gate_acc", 0.0)
        global_step = ckpt.get("global_step", start_epoch * steps_per_epoch)
        print(f"Resumed from epoch {start_epoch} (global_step={global_step})")
        # Sync E2ELoss update counter with current epoch so o2m/o2o ratio continues correctly
        if args.arch in ("unified", "fused") and normal_criterion is not None:
            normal_criterion.updates = start_epoch
            normal_criterion.o2m = normal_criterion.decay(start_epoch)
            normal_criterion.o2o = max(normal_criterion.total - normal_criterion.o2m, 0)
            print(f"  E2ELoss synced: o2m={normal_criterion.o2m:.3f} o2o={normal_criterion.o2o:.3f}")
    args.warmup_epochs = max(args.warmup_epochs, 1)

    # ── Training schedule ──
    def apply_train_schedule(epoch):
        nonlocal backbone_lr_scale_actual
        if args.arch == "fused":
            phase = model.set_phase(epoch)
            if "fusion_only" in phase or "fusion_head" in phase:
                backbone_lr_scale_actual = 0.0
            else:
                backbone_lr_scale_actual = args.backbone_lr_scale
            if epoch in (10, 15):
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p in optimizer.state and "momentum_buffer" in optimizer.state[p]:
                            optimizer.state[p]["momentum_buffer"].zero_()
                for m in model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.reset_running_stats()
            return phase
        if args.schedule == "freeze5_head5":
            if epoch < 5:
                for p in model.model.parameters():
                    p.requires_grad_(False)
                backbone_lr_scale_actual = args.backbone_lr_scale
                return "backbone_frozen"
            elif epoch < 10:
                for p in model.parameters():
                    p.requires_grad_(False)
                for p in model.head.parameters():
                    p.requires_grad_(True)
                backbone_lr_scale_actual = 0.0
                return "head_only"
            else:
                for p in model.parameters():
                    p.requires_grad_(True)
                backbone_lr_scale_actual = args.backbone_lr_scale
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p in optimizer.state and "momentum_buffer" in optimizer.state[p]:
                            optimizer.state[p]["momentum_buffer"].zero_()
                for m in model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.reset_running_stats()
                return "all"
        else:
            if epoch == 0 and args.freeze_backbone_epochs > 0:
                for p in model.model.parameters():
                    p.requires_grad_(False)
                backbone_lr_scale_actual = args.backbone_lr_scale
                print(f"Backbone frozen (head-only) for {args.freeze_backbone_epochs} epochs")
                return "backbone_frozen"
            if epoch == args.freeze_backbone_epochs and args.freeze_backbone_epochs > 0:
                for p in model.model.parameters():
                    p.requires_grad_(True)
                backbone_lr_scale_actual = args.backbone_lr_scale
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p in optimizer.state and "momentum_buffer" in optimizer.state[p]:
                            optimizer.state[p]["momentum_buffer"].zero_()
                for m in model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.reset_running_stats()
                print(f"  [UNFREEZE] Backbone unfrozen at epoch {epoch+1}")
                return "all"
            return None

    # Training loop
    print(f"{args.epochs} epochs | arch = {args.arch}, batch_size = {args.batch}, warmup = {args.warmup_epochs}, "
          f"lr = {args.lr} (cos_decay), wd = {args.wd_start} →  {args.wd_end}, gamma {args.gamma_start} →  {args.gamma_end}, "
          f"label_smoothing = {args.label_smoothing}, schedule = {args.schedule}")
    
    train_loss_history = []
    val_loss_history = []
    early_stop_triggered = False
    loss_crashed = False

    for epoch in range(start_epoch, args.epochs):
        phase = apply_train_schedule(epoch)
        if phase:
            print(f"  [SCHEDULE] epoch {epoch+1}: {phase}")
        # ── Cosine factor for gamma (full-range, no warmup needed) ──
        frac = epoch / max(args.epochs - 1, 1)
        gamma_cos = (1 + math.cos(math.pi * frac)) / 2

        # ── WarmUp factor for WD ──
        warm_f = epoch/max(args.warmup_epochs - 1, 1)
        
        # ── Cosine factor for WD (post-warmup) ──
        t = max(epoch - args.warmup_epochs, 0)
        T = max(args.epochs - args.warmup_epochs, 1)
        cos_f = 0.25 + 0.75*math.cos(math.pi * t / T)

        # ── Warmup + cosine-annealed weight decay ──
        current_wd = max(args.wd_start * min(cos_f,warm_f),(args.wd_end if args.epochs>1 else 0.))
        for i, pg in enumerate(optimizer.param_groups):
            if pg["weight_decay"] != 0.0:
                pg["weight_decay"] = current_wd
        
        # ── Cosine-annealed focal gamma ──
        current_gamma = args.gamma_end + (args.gamma_start - args.gamma_end) * gamma_cos
        if args.arch in ("unified", "fused"):
            normal_criterion.one2many.bce.gamma = current_gamma
            normal_criterion.one2one.bce.gamma = current_gamma
        else:
            for crit in (normal_criterion, cube_criterion):
                crit.one2many.bce.gamma = current_gamma
                crit.one2one.bce.gamma = current_gamma

        train_ds.set_epoch(epoch)
        model.train()
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_comp = torch.zeros(4, device=device)
        num_batches = 0
        nan_batches = 0
        zero_loss_batches = 0

        # Save safe pre-epoch checkpoint for rollback if NaN weights detected
        safe_state = {k: v.clone() for k, v in model.state_dict().items()}
        safe_opt_state = copy.deepcopy(optimizer.state_dict())

        if global_step < warmup_steps:
            display_lr = 1e-5 + (args.lr - 1e-5) * global_step / max(warmup_steps, 1)
        else:
            t = epoch - args.warmup_epochs
            T = max(args.epochs - args.warmup_epochs, 1)
            cos_val = 0.5 * (1 + math.cos(math.pi * t / T))
            display_lr = args.lr * (0.01 + 0.99 * cos_val)
        if len(optimizer.param_groups) == 8:
            lr_scales = [1.0, 1.0, 1.0, 1.0, backbone_lr_scale_actual, backbone_lr_scale_actual, backbone_lr_scale_actual, backbone_lr_scale_actual]
        else:
            lr_scales = [1.0, 1.0, backbone_lr_scale_actual, backbone_lr_scale_actual]
        for i, pg in enumerate(optimizer.param_groups):
            pg["lr"] = display_lr * lr_scales[i]
        # Gradient clip schedule: tight early (0.5×) → loose late (2.0×)
        epoch_progress = epoch / max(args.epochs - 1, 1)
        current_grad_clip = args.grad_clip * (0.5 + 1.5 * epoch_progress)
        print(f"Epoch {epoch+1:3d}/{args.epochs} | head_lr={display_lr:.6f} | backbone_lr={display_lr*backbone_lr_scale_actual:.6f} | wd={current_wd:.6f} | γ={current_gamma:.2f} | grad_clip={current_grad_clip:.3f}")

        # ── Training loop ──
        running_loss_avg = 1.0  # EMA of finite loss for NaN penalty replacement
        if args.arch in ("unified", "fused"):
            pbar = tqdm(train_loader, desc=f"  [{epoch+1}]", leave=False)
            optimizer.zero_grad()
            for batch_idx_in_epoch, batch in enumerate(pbar):
                if global_step < warmup_steps:
                    warmup_lr = 1e-5 + (args.lr - 1e-5) * global_step / max(warmup_steps, 1)
                    for i, pg in enumerate(optimizer.param_groups):
                        pg["lr"] = warmup_lr * lr_scales[i]
                global_step += 1
                imgs = batch["img"].to(device, non_blocking=True).float()
                batch_gpu = {
                    "img": imgs,
                    "cls": batch["cls"].to(device, dtype=torch.float32, non_blocking=True),
                    "bboxes": batch["bboxes"].to(device, dtype=torch.float32, non_blocking=True),
                    "batch_idx": batch["batch_idx"].to(device, non_blocking=True),
                }
                preds = model(imgs)
                # Detect NaN in model predictions — skip batch if corrupted
                _pred_has_nan = any(torch.isnan(v).any() for v in preds if isinstance(v, torch.Tensor))
                if _pred_has_nan:
                    nan_batches += 1
                    print(f"  [NAN] NaN in model output at batch {num_batches} (total_nan_batches={nan_batches})", flush=True)
                    if nan_batches >= 5:
                        print(f"  [CRASH] {nan_batches} NaN batches — model diverged.", flush=True)
                        loss_crashed = True
                        break
                    continue  # skip backward for NaN batches
                loss_val, _ = normal_criterion(preds, batch_gpu)
                total_loss = loss_val.sum() / max(args.accumulate, 1)

                batch_loss_avg = loss_val.mean().item()
                running_loss_avg = 0.99 * running_loss_avg + 0.01 * batch_loss_avg

                if epoch_loss > 0 and num_batches > 200 and epoch_loss / num_batches < 1e-4:
                    zero_loss_batches += 1
                else:
                    zero_loss_batches = 0
                if zero_loss_batches >= 200:
                    print(f"  [CRASH] Running avg loss={epoch_loss/num_batches:.6f} < 1e-4 for 200+ batches. Saving crash checkpoint.", flush=True)
                    torch.save({
                        "epoch": epoch, "arch": args.arch,
                        "model_state_dict": model.state_dict(),
                        "train_loss_history": train_loss_history,
                        "val_loss_history": val_loss_history,
                        "crash_reason": "loss_zero_saturation",
                    }, out_dir / "weights" / "crash.pt")
                    loss_crashed = True
                    break

                total_loss.backward()

                if (batch_idx_in_epoch + 1) % args.accumulate == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=current_grad_clip)
                    optimizer.step()
                    for p in model.parameters():
                        if p.requires_grad:
                            p.data.clamp_(-1000.0, 1000.0)
                    # Clamp BN running stats to prevent NaN propagation
                    for m in model.modules():
                        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
                            if torch.isnan(m.running_mean).any() or torch.isnan(m.running_var).any():
                                m.running_mean = torch.nan_to_num(m.running_mean, nan=0.0)
                                m.running_var = torch.nan_to_num(m.running_var, nan=1.0)
                            m.running_mean.clamp_(-1e6, 1e6)
                            m.running_var.clamp_(1e-6, 1e6)
                    # Detect NaN weights — rollback if corrupted
                    has_nan = any(torch.isnan(p).any() for p in model.parameters() if p.requires_grad)
                    if has_nan:
                        print(f"\n  [NAN_WEIGHTS] NaN detected in model weights at batch {num_batches} epoch {epoch+1}! Rolling back to pre-epoch checkpoint.", flush=True)
                        model.load_state_dict(safe_state)
                        optimizer.load_state_dict(safe_opt_state)
                        # Reduce backbone LR by 4x and retry
                        for i, pg in enumerate(optimizer.param_groups):
                            if lr_scales[i] < 1.0:
                                pg["lr"] *= 0.25
                        print(f"  [ROLLBACK] Restored clean weights, reduced backbone LR. Continuing...", flush=True)
                        nan_batches += 1
                        if nan_batches >= 3:
                            print(f"  [CRASH] NaN weight corruption repeated {nan_batches} times. Stopping epoch.", flush=True)
                            loss_crashed = True
                            break
                    optimizer.zero_grad()

                epoch_loss += total_loss.item() * max(args.accumulate, 1)
                epoch_comp += loss_val.detach()
                num_batches += 1
                pbar.set_postfix(loss=f"{epoch_loss / max(num_batches, 1):.3f}")

                if num_batches % 2000 == 0:
                    _ckpt_mid = {
                        "epoch": epoch, "arch": args.arch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "steps_per_epoch": steps_per_epoch,
                        "best_val_loss": best_val_loss,
                        "best_gate_acc": best_gate_acc,
                        "train_loss_history": train_loss_history,
                        "val_loss_history": val_loss_history,
                    }
                    torch.save(_ckpt_mid, out_dir / "weights" / "last.pt")

            # Flush any remaining accumulated gradients
            if (num_batches % args.accumulate) != 0:
                if num_batches > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=current_grad_clip)
                    optimizer.step()
                    for p in model.parameters():
                        if p.requires_grad:
                            p.data.clamp_(-1000.0, 1000.0)
                    has_nan = any(torch.isnan(p).any() for p in model.parameters() if p.requires_grad)
                    if has_nan:
                        print(f"\n  [NAN_WEIGHTS] NaN in flush step epoch {epoch+1}. Rolling back.", flush=True)
                        model.load_state_dict(safe_state)
                        optimizer.load_state_dict(safe_opt_state)
                    optimizer.zero_grad()
        else:  # moe
            pbar = tqdm(train_loader, desc=f"  [{epoch+1}]", leave=False)
            optimizer.zero_grad()
            for normal_batch, cube_batch, gate_targets in pbar:
                if global_step < warmup_steps:
                    warmup_lr = 1e-5 + (args.lr - 1e-5) * global_step / max(warmup_steps, 1)
                    for i, pg in enumerate(optimizer.param_groups):
                        pg["lr"] = warmup_lr * lr_scales[i]
                global_step += 1
                imgs = normal_batch["img"].to(device).float()
                gate_targets = gate_targets.to(device).view(-1, 1)
                n_normal = normal_batch["cls"].shape[0]
                n_cube = cube_batch["cls"].shape[0]
                preds = model(imgs)

                normal_batch_gpu = {
                    "img": imgs,
                    "cls": normal_batch["cls"].to(device, dtype=torch.float32),
                    "bboxes": normal_batch["bboxes"].to(device, dtype=torch.float32),
                    "batch_idx": normal_batch["batch_idx"].to(device),
                }
                normal_loss_val, _ = normal_criterion(preds["normal"], normal_batch_gpu)
                normal_loss_sum = normal_loss_val.sum()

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

                w_normal, w_cube = compute_cross_head_weights(n_normal, n_cube)
                cross_head_loss = w_normal * normal_loss_sum + w_cube * cube_loss_sum

                gw = compute_gate_weights(gate_targets)
                raw_gate_loss = gate_criterion(preds["gate_logit"], gate_targets)
                gate_loss = (raw_gate_loss * gw).sum() / gw.sum()
                total_loss = cross_head_loss + gate_loss

                if torch.isnan(total_loss).any():
                    print(f"  [SKIP] NaN at batch {num_batches}", flush=True)
                    continue

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=current_grad_clip)
                optimizer.step()
                for p in model.parameters():
                    if p.requires_grad:
                        p.data.clamp_(-1000.0, 1000.0)
                epoch_loss += total_loss.item()
                num_batches += 1
                pbar.set_postfix(loss=f"{epoch_loss / max(num_batches, 1):.3f}")

        if loss_crashed:
            print(f"  [CRASH] Training stopped due to collapsed loss.")
            break

        # Transition one2many → one2one weighting (E2ELoss decay schedule)
        if args.arch in ("unified", "fused"):
            normal_criterion.update()

        avg_loss = epoch_loss / max(num_batches, 1)
        avg_comp = epoch_comp / max(num_batches, 1)
        epoch_time = time.time() - epoch_start

        # Validation
        val_metrics = None
        if (epoch + 1) % args.val_interval == 0 or epoch == start_epoch:
            val_metrics = validate(args.arch, model, val_loader,
                                   normal_criterion, cube_criterion, gate_criterion, device)
            if args.arch in ("unified", "fused"):
                val_str = (f" | val_loss={val_metrics['loss']:.3f} "
                           f"det/img@90={val_metrics['det_per_img_90']:.2f} "
                           f"@75={val_metrics['det_per_img_75']:.2f} "
                           f"@50={val_metrics['det_per_img_50']:.1f} "
                           f"maxconf={val_metrics['mean_maxconf']:.4f}")
            else:
                val_str = (f" | val_norm={val_metrics['normal_loss']:.3f} "
                           f"val_cube={val_metrics['cube_loss']:.4f} "
                           f"gate_acc={val_metrics['gate_acc']:.3f}")
        else:
            val_str = ""

        o2m_str = f" o2m={normal_criterion.o2m:.3f}" if args.arch in ("unified", "fused") else ""
        comp_str = f" box={avg_comp[0]:.3f} cls={avg_comp[1]:.3f} dfl={avg_comp[2]:.3f} ang={avg_comp[3]:.3f}"
        print(f"  loss={avg_loss:.3f}{comp_str}{o2m_str} | {epoch_time:.1f}s{val_str}")

        # ── Early stopping: check last 3 validation points ──
        train_loss_history.append(avg_loss)
        if val_metrics is not None:
            val_loss_history.append(val_metrics.get("loss", val_metrics.get("normal_loss", avg_loss)))
            if args.early_stop and len(val_loss_history) >= 3:
                last3_train = train_loss_history[-3:]
                last3_val = val_loss_history[-3:]
                if (last3_train[0] < last3_train[1] < last3_train[2] and
                    last3_val[0] < last3_val[1] < last3_val[2]):
                    print(f"  [EARLY STOP] Train+val loss increased for 3 consecutive validation epochs. Stopping.")
                    early_stop_triggered = True
                    break

        # Save checkpoints
        ckpt = {
            "epoch": epoch,
            "arch": args.arch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "steps_per_epoch": steps_per_epoch,
            "best_val_loss": best_val_loss,
            "best_gate_acc": best_gate_acc,
            "train_loss_history": train_loss_history,
            "val_loss_history": val_loss_history,
        }
        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, out_dir / "weights" / f"epoch_{epoch+1}.pt")

        if args.arch in ("unified", "fused"):
            if val_metrics and val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                ckpt["best_val_loss"] = best_val_loss
                det_per_img = val_metrics.get("det_per_img", 0)
                if det_per_img >= 0.5:
                    torch.save(ckpt, out_dir / "weights" / "best.pt")
                    print(f"  [BEST] New best model saved (val_loss={best_val_loss:.4f}, det/img={det_per_img:.2f})")
                else:
                    print(f"  [SKIP] val_loss improved but det/img={det_per_img:.2f} < 0.5, not saving best")
        else:
            if val_metrics and val_metrics["gate_acc"] > best_gate_acc:
                best_gate_acc = val_metrics["gate_acc"]
                ckpt["best_gate_acc"] = best_gate_acc
                torch.save(ckpt, out_dir / "weights" / "best_gate.pt")

        torch.save(ckpt, out_dir / "weights" / "last.pt")

    if not early_stop_triggered and not loss_crashed:
        torch.save({
            "epoch": args.epochs - 1,
            "arch": args.arch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "steps_per_epoch": steps_per_epoch,
        }, out_dir / "weights" / "last.pt")

    print(f"Training complete. Results in {out_dir}")


if __name__ == "__main__":
    main()
