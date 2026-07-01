#!/usr/bin/env python3
"""Visualise MoE augmentation pipeline — 4 panels.

  Panel 1 — ORIGINAL    native res, original labels
  Panel 2 — CURRENT     cube_aug → letterbox → flip
  Panel 3 — EASY+       cube_aug → RandomPerspective(mild) → HSV → flip
  Panel 4 — FULL        cube_aug → mosaic → mixUp → RandomPerspective → HSV → flip

Since cube labels use ``class_offset=1000``, normal (COCO/DOTA = 0–94) and
cube (1000–1065) labels can be reliably separated by class ID even after
mosaic / mixup concatenation.
"""

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from datasets.cube_augmenter import OnTheFlyCubeAugmentation

# ---------------------------------------------------------------------------
# Cached index loaders
# ---------------------------------------------------------------------------
_COCO_INDEX_CACHE = {}
_DOTA_INDEX_CACHE = {}


def _load_coco_index(json_path):
    key = str(json_path)
    if key in _COCO_INDEX_CACHE:
        return _COCO_INDEX_CACHE[key]
    t0 = time.time()
    with open(json_path) as f:
        coco = json.load(f)
    cat_map = {cat["id"]: i for i, cat in enumerate(sorted(coco["categories"], key=lambda x: x["id"]))}
    name_to_info = {}
    for img in coco["images"]:
        name_to_info[img["file_name"]] = (img["id"], img["width"], img["height"])
    img_to_anns = defaultdict(list)
    for ann in coco["annotations"]:
        cls_id = cat_map.get(ann["category_id"])
        if cls_id is None:
            continue
        x, y, w, bh = ann["bbox"]
        seg = ann.get("segmentation")
        if isinstance(seg, list) and len(seg) > 0 and isinstance(seg[0], list):
            seg = seg[0]
        else:
            seg = None
        img_to_anns[ann["image_id"]].append((cls_id, x, y, w, bh, seg))
    _COCO_INDEX_CACHE[key] = (name_to_info, img_to_anns)
    print(f"  [cache] COCO index ({len(name_to_info)} imgs, {len(coco['annotations'])} anns) {time.time()-t0:.1f}s")
    return name_to_info, img_to_anns


def _load_dota_index(ann_dir):
    key = str(ann_dir)
    if key in _DOTA_INDEX_CACHE:
        return _DOTA_INDEX_CACHE[key]
    t0 = time.time()
    idx = {}
    for ann_file in sorted(Path(ann_dir).glob("*.txt")):
        img_name = f"{ann_file.stem}.png"
        entries = []
        for line in ann_file.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            coords = list(map(float, parts[:8]))
            cls_name = parts[8]
            cls_id = DOTA_NAME_TO_ID.get(cls_name)
            if cls_id is None:
                continue
            entries.append((cls_id + DOTA_OFFSET, *coords))
        if entries:
            idx[img_name] = entries
    _DOTA_INDEX_CACHE[key] = idx
    print(f"  [cache] DOTA index ({len(idx)} imgs) {time.time()-t0:.1f}s")
    return idx


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DOTA_NAMES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]
DOTA_NAME_TO_ID = {n: i for i, n in enumerate(DOTA_NAMES)}
DOTA_OFFSET = 80

COLOR_NORMAL = (255, 0, 0)
COLOR_CUBE = (0, 165, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_BG = (32, 32, 32)
COLOR_GREEN = (0, 255, 0)
COLOR_MAGENTA = (255, 0, 255)

PANEL_H = 480
IMGSZ = 640


# ---------------------------------------------------------------------------
# Image / label loaders
# ---------------------------------------------------------------------------

def image_file_list(coco_cfg, dota_cfg):
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = []
    root = Path(coco_cfg.get("path", ".")) / "train2017"
    if root.exists():
        coco_json = Path(coco_cfg.get("path", ".")) / "annotations" / "instances_train2017.json"
        for p in sorted(root.iterdir()):
            if p.suffix.lower() in img_exts:
                files.append((str(p), "coco", str(coco_json)))
    dota_root = Path(dota_cfg.get("path", "."))
    dota_train = dota_root / "train" / "images"
    dota_ann = dota_root / "train" / "annotations" / "version1.0"
    if dota_train.exists() and dota_ann.exists():
        for p in sorted(dota_train.iterdir()):
            if p.suffix.lower() in img_exts:
                files.append((str(p), "dota", str(dota_ann)))
    return files


def load_labels(source, im_file, ann_path):
    if source == "coco":
        return _coco_anns_for_image(im_file, ann_path)
    return _dota_anns_for_image(im_file, ann_path)


def _coco_anns_for_image(im_file, coco_json_path):
    name_to_info, img_to_anns = _load_coco_index(coco_json_path)
    fname = Path(im_file).name
    info = name_to_info.get(fname)
    if info is None:
        return None, None, np.empty((0, 9), dtype=np.float32)
    img_id, img_w, img_h = info
    anns = img_to_anns.get(img_id, [])
    rows = []
    for cls_id, x, y, bw, bh, seg in anns:
        if seg is not None and len(seg) >= 6:
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
            rect = cv2.minAreaRect(pts)
            box = cv2.boxPoints(rect)
            box[:, 0] /= img_w
            box[:, 1] /= img_h
        else:
            box = np.array([
                [x / img_w, y / img_h],
                [(x + bw) / img_w, y / img_h],
                [(x + bw) / img_w, (y + bh) / img_h],
                [x / img_w, (y + bh) / img_h],
            ], dtype=np.float32)
        rows.append([float(cls_id), box[0, 0], box[0, 1], box[1, 0], box[1, 1],
                     box[2, 0], box[2, 1], box[3, 0], box[3, 1]])
    return img_w, img_h, np.array(rows, dtype=np.float32) if rows else np.empty((0, 9), dtype=np.float32)


def _dota_anns_for_image(im_file, ann_dir):
    ann_path = Path(ann_dir) / f"{Path(im_file).stem}.txt"
    if not ann_path.exists():
        return None, None, np.empty((0, 9), dtype=np.float32)
    img = cv2.imread(im_file)
    if img is None:
        return None, None, np.empty((0, 9), dtype=np.float32)
    h, w = img.shape[:2]
    rows = []
    for line in ann_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 9:
            continue
        coords = list(map(float, parts[:8]))
        cls_name = parts[8]
        cls_id = DOTA_NAME_TO_ID.get(cls_name)
        if cls_id is None:
            continue
        x1, y1, x2, y2, x3, y3, x4, y4 = coords
        rows.append([float(cls_id + DOTA_OFFSET),
                     x1 / w, y1 / h, x2 / w, y2 / h,
                     x3 / w, y3 / h, x4 / w, y4 / h])
    return h, w, np.array(rows, dtype=np.float32) if rows else np.empty((0, 9), dtype=np.float32)


def load_random_record(all_files, cube_aug):
    """Load random image+labels, apply cube_aug. Returns (img, labels9, n_orig)."""
    entry = random.choice(all_files)
    imf, src, ap = entry
    _, _, lbs = load_labels(src, imf, ap)
    img = cv2.imread(imf)
    if img is None or len(lbs) == 0:
        return load_random_record(all_files, cube_aug)
    n_orig = len(lbs)
    img, lbs = cube_aug(img, lbs)
    return img, lbs, n_orig


# ---------------------------------------------------------------------------
# Augmentation primitives (mirror MoEDataset)
# ---------------------------------------------------------------------------

def fliplr_labels(labels9):
    if len(labels9) == 0:
        return labels9
    f = labels9.copy()
    for i in range(4):
        f[:, 1 + i * 2] = 1.0 - labels9[:, 1 + i * 2]
    for i in range(len(f)):
        x = f[i, 1::2].copy()
        y = f[i, 2::2].copy()
        f[i, 1::2] = [x[3], x[2], x[1], x[0]]
        f[i, 2::2] = [y[3], y[2], y[1], y[0]]
    return f


def letterbox(img, target_sz):
    h, w = img.shape[:2]
    scale = target_sz / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pw = (target_sz - nw) // 2
    ph = (target_sz - nh) // 2
    canvas = np.full((target_sz, target_sz, 3), 114, dtype=np.uint8)
    canvas[ph:ph + nh, pw:pw + nw] = resized
    return canvas, scale, pw, ph


def adjust_labels(labels9, orig_w, orig_h, scale, pad_w, pad_h, imgsz):
    if len(labels9) == 0:
        return labels9
    adj = labels9.copy()
    for i in range(4):
        adj[:, 1 + i * 2] = labels9[:, 1 + i * 2] * orig_w * scale + pad_w
        adj[:, 2 + i * 2] = labels9[:, 2 + i * 2] * orig_h * scale + pad_h
    adj[:, 1::2] /= imgsz
    adj[:, 2::2] /= imgsz
    return adj


def random_perspective(img, labels9, imgsz, degrees=0, translate=0.1, scale=0.4, shear=3.0, perspective=0.0):
    h, w = img.shape[:2]
    C = np.eye(3, dtype=np.float32)
    C[0, 2] = -w / 2.0
    C[1, 2] = -h / 2.0

    P = np.eye(3, dtype=np.float32)
    P[2, 0] = random.uniform(-perspective, perspective)
    P[2, 1] = random.uniform(-perspective, perspective)

    R = np.eye(3, dtype=np.float32)
    a = random.uniform(-degrees, degrees)
    s = random.uniform(max(0.3, 1.0 - scale), 1.0 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)
    S[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)

    T = np.eye(3, dtype=np.float32)
    T[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * imgsz
    T[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * imgsz

    M = T @ S @ R @ P @ C

    if perspective != 0:
        img_out = cv2.warpPerspective(img, M, (imgsz, imgsz), borderValue=(114, 114, 114))
    else:
        img_out = cv2.warpAffine(img, M[:2], (imgsz, imgsz), borderValue=(114, 114, 114))

    if len(labels9) == 0:
        return img_out, labels9

    n = len(labels9)
    corners = labels9[:, 1:].reshape(-1, 8).astype(np.float32)
    xy = np.ones((n * 4, 3), dtype=np.float32)
    xy[:, :2] = corners.reshape(n * 4, 2)
    xy[:, 0] *= w
    xy[:, 1] *= h

    xy_t = xy @ M.T
    xy_t = xy_t[:, :2] / xy_t[:, 2:3] if perspective != 0 else xy_t[:, :2]
    new_c = xy_t.reshape(n, 4, 2)

    old_c = corners.reshape(n, 4, 2).copy()
    old_c[:, :, 0] *= w
    old_c[:, :, 1] *= h

    def _area(pts):
        xs, ys = pts[:, 0], pts[:, 1]
        return 0.5 * abs((xs * np.roll(ys, 1) - ys * np.roll(xs, 1)).sum())

    old_a = np.array([_area(p) for p in old_c], dtype=np.float32)
    pre_a = np.array([_area(p) for p in new_c], dtype=np.float32)

    # Clip to image bounds
    new_c[:, :, 0] = new_c[:, :, 0].clip(0, imgsz - 1)
    new_c[:, :, 1] = new_c[:, :, 1].clip(0, imgsz - 1)

    post_a = np.array([_area(p) for p in new_c], dtype=np.float32)

    # Keep if at least 20% of polygon remains inside image
    keep = (post_a / (pre_a + 1e-16) > 0.2)
    keep &= (post_a / (old_a + 1e-16) > 0.02)

    xs = new_c[:, :, 0]
    ys = new_c[:, :, 1]
    keep &= (xs.max(1) - xs.min(1) > 2) & (ys.max(1) - ys.min(1) > 2)

    labels9 = labels9[keep].copy()
    new_c = new_c[keep]
    if len(labels9) > 0:
        new_c[:, :, 0] /= imgsz
        new_c[:, :, 1] /= imgsz
        labels9[:, 1:] = new_c.reshape(-1, 8)
    return img_out, labels9


def hsv_jitter(img, h_gain=0.015, s_gain=0.7, v_gain=0.4):
    dtype = img.dtype
    img_f = img.astype(np.float32) / 255.0
    dh = random.uniform(-h_gain, h_gain)
    ds = random.uniform(1.0 - s_gain, 1.0 + s_gain)
    dv = random.uniform(1.0 - v_gain, 1.0 + v_gain)
    hsv = cv2.cvtColor(img_f, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0] + dh * 180.0) % 180.0
    hsv[..., 1] = (hsv[..., 1] * ds).clip(0, 1)
    hsv[..., 2] = (hsv[..., 2] * dv).clip(0, 1)
    img_f = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return (img_f * 255.0).clip(0, 255).astype(dtype)


def mosaic4(img, labels9, n_orig, all_files, cube_aug, imgsz):
    """4-image mosaic (same logic as MoEDataset._mosaic4)."""
    s2 = imgsz * 2
    yc = int(random.uniform(imgsz * 0.5, imgsz * 1.5))
    xc = int(random.uniform(imgsz * 0.5, imgsz * 1.5))
    canvas = np.full((s2, s2, 3), 114, dtype=np.uint8)
    all_lbs = [(labels9.copy(), n_orig)]
    sources = [(img, labels9, n_orig)]
    for _ in range(3):
        try:
            im_i, lb_i, n_i = load_random_record(all_files, cube_aug)
        except (RecursionError, IndexError):
            im_i, lb_i = img.copy(), labels9.copy()
            n_i = n_orig
        sources.append((im_i, lb_i, n_i))
    quad = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for (im_i, lb_i, n_i), (qy, qx) in zip(sources, quad):
        hi, wi = im_i.shape[:2]
        sc = random.uniform(0.5, 1.5) * imgsz / max(hi, wi)
        nw, nh = max(1, int(wi * sc)), max(1, int(hi * sc))
        im_r = cv2.resize(im_i, (nw, nh), interpolation=cv2.INTER_LINEAR)

        if qx == 0 and qy == 0:
            x1a, y1a = xc - nw, yc - nh
        elif qx == 1 and qy == 0:
            x1a, y1a = xc, yc - nh
        elif qx == 0 and qy == 1:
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

        if len(lb_i) > 0:
            adj = lb_i.copy()
            # Offset = canvas position minus source crop offset
            offset_x = x1a_t - x1s
            offset_y = y1a_t - y1s
            for j in range(4):
                adj[:, 1 + j * 2] = lb_i[:, 1 + j * 2] * wi * sc + offset_x
                adj[:, 2 + j * 2] = lb_i[:, 2 + j * 2] * hi * sc + offset_y
            all_lbs.append((adj, n_i))

    concat = np.concatenate([a for a, _ in all_lbs if len(a) > 0], axis=0)
    concat[:, 1::2] /= s2
    concat[:, 2::2] /= s2
    return canvas, concat


def mixup(img, labels9, all_files, cube_aug):
    im2, lb2, _ = load_random_record(all_files, cube_aug)
    # Resize im2 to match img's spatial size so alpha blend works
    h, w = img.shape[:2]
    im2 = cv2.resize(im2, (w, h), interpolation=cv2.INTER_LINEAR)
    r = np.random.beta(8.0, 8.0)
    img = (img * r + im2 * (1 - r)).astype(np.uint8)
    labels9 = np.concatenate([labels9, lb2], axis=0)
    return img, labels9


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_obb(img, corners_norm, color):
    h, w = img.shape[:2]
    pts = corners_norm.reshape(4, 2).copy()
    pts[:, 0] *= w
    pts[:, 1] *= h
    pts = pts.astype(np.int32)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)


def draw_labels(img, labels9, color_fn):
    for row in labels9:
        draw_obb(img, row[1:9], color_fn(int(row[0])))


def _split_labels(labels9):
    """Split labels into normal (cls < 950) and cube (cls >= 950) by class ID."""
    if len(labels9) == 0:
        return np.empty((0, 9), dtype=np.float32), np.empty((0, 9), dtype=np.float32)
    cube_mask = labels9[:, 0] >= 950  # cube offset is 1000
    normal = labels9[~cube_mask]
    cube = labels9[cube_mask].copy()
    if len(cube) > 0:
        cube[:, 0] -= 1000
    return normal, cube


def make_panel(img_bgr, labels9, n_orig, title, subtitle="", resize_to=PANEL_H):
    """Create a panel image with labels drawn and title overlay."""
    out = img_bgr.copy()
    orig_9, cube_9 = _split_labels(labels9)

    draw_labels(out, orig_9, lambda c: (COLOR_NORMAL if c < 95 else COLOR_GREEN))
    draw_labels(out, cube_9, lambda c: COLOR_CUBE)

    h, w = out.shape[:2]
    scale_to = resize_to / h
    nw = int(w * scale_to)
    out = cv2.resize(out, (nw, resize_to), interpolation=cv2.INTER_LINEAR)

    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (8, resize_to - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return out


def make_canvas_panel(img_640, labels9, n_orig, title, subtitle=""):
    """Panel for 640×640 canvas output."""
    out = img_640.copy()
    orig_9, cube_9 = _split_labels(labels9)

    draw_labels(out, orig_9, lambda c: COLOR_NORMAL)
    draw_labels(out, cube_9, lambda c: COLOR_CUBE)

    # Show letterbox padding by adding a 1-px border highlight
    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (8, IMGSZ - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualise MoE augmentation pipeline — 4 panels")
    parser.add_argument("--data", type=str, default="data/coco.yaml")
    parser.add_argument("--dota-data", type=str, default="data/dota.yaml")
    parser.add_argument("--cube-dir", type=str, default="/mnt/HDD1/Project_Data/classes_full/classes")
    parser.add_argument("--cube-p", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--num-images", type=int, default=6)
    parser.add_argument("--output", type=str, default="pipeline_vis")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    imgsz = args.imgsz

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    coco_cfg = yaml.safe_load(open(args.data))
    dota_cfg = yaml.safe_load(open(args.dota_data))
    all_files = image_file_list(coco_cfg, dota_cfg)
    print(f"Found {len(all_files)} training images")

    selected = random.sample(all_files, min(args.num_images, len(all_files)))

    cube_aug = OnTheFlyCubeAugmentation(
        dice_root_dir=args.cube_dir, class_offset=1000, obb_mode=True, p=args.cube_p,
    )
    print(f"Cube classes: {len(cube_aug.available_cube_ids)}, p={args.cube_p}")

    for img_idx, (im_file, source, ann_path) in enumerate(selected):
        fname = Path(im_file).name
        stem = Path(im_file).stem

        img_w, img_h, labels9 = load_labels(source, im_file, ann_path)
        if img_w is None:
            print(f"  SKIP (no labels): {im_file}")
            continue
        n_orig = len(labels9)
        img_bgr = cv2.imread(im_file)
        if img_bgr is None:
            print(f"  SKIP (no image): {im_file}")
            continue

        # ── Panel 1: Original ────────────────────────────────────────
        p1 = make_panel(img_bgr, labels9, n_orig,
                        f"ORIGINAL ({img_w}x{img_h})", f"{n_orig} objects")

        # ── Panel 2: Current pipeline (cube_aug → letterbox → flip) ──
        img_c, lbs_c = cube_aug(img_bgr, labels9.copy())
        n_aug = len(lbs_c)
        h_c, w_c = img_c.shape[:2]
        canvas_c, sc_c, pw_c, ph_c = letterbox(img_c, imgsz)
        lbs_c = adjust_labels(lbs_c, w_c, h_c, sc_c, pw_c, ph_c, imgsz)
        flip_c = random.random() < 0.5
        if flip_c:
            canvas_c = np.fliplr(canvas_c).copy()
            lbs_c = fliplr_labels(lbs_c)
        p2 = make_canvas_panel(canvas_c, lbs_c, n_orig,
                               f"CURRENT ({imgsz}x{imgsz})",
                               f"cube={max(0,n_aug-n_orig)} flip={flip_c} pad=({pw_c},{ph_c})")

        # ── Panel 3: Easy+ (cube_aug → RandomPerspective mild → HSV mild → flip) ──
        img_e, lbs_e = cube_aug(img_bgr, labels9.copy())
        img_e, lbs_e = random_perspective(img_e, lbs_e, imgsz,
                                          degrees=0, translate=0.05, scale=0.15,
                                          shear=1.0, perspective=0.0)
        if random.random() < 0.5:
            img_e = hsv_jitter(img_e, h_gain=0.005, s_gain=0.2, v_gain=0.1)
        flip_e = random.random() < 0.5
        if flip_e:
            img_e = np.fliplr(img_e).copy()
            lbs_e = fliplr_labels(lbs_e)
        p3 = make_canvas_panel(img_e, lbs_e, n_orig,
                               f"EASY+ ({imgsz}x{imgsz})",
                               f"cube={max(0,len(lbs_e)-n_orig)} flip={flip_e}")

        # ── Panel 4: Full (cube_aug → mosaic → mixup → RandomPerspective → HSV → flip)
        img_f, lbs_f = cube_aug(img_bgr, labels9.copy())
        # Mosaic
        if random.random() < 0.75:
            img_f, lbs_f = mosaic4(img_f, lbs_f, n_orig, all_files, cube_aug, imgsz)
            n_orig_f = n_orig  # n_orig stays as from the base image
        else:
            n_orig_f = n_orig
        # MixUp
        if random.random() < 0.5:
            img_f, lbs_f = mixup(img_f, lbs_f, all_files, cube_aug)
        # RandomPerspective (full strength)
        img_f, lbs_f = random_perspective(img_f, lbs_f, imgsz,
                                          degrees=0, translate=0.1, scale=0.4,
                                          shear=3.0, perspective=0.0)
        # HSV
        if random.random() < 0.8:
            img_f = hsv_jitter(img_f, h_gain=0.015, s_gain=0.7, v_gain=0.4)
        flip_f = random.random() < 0.5
        if flip_f:
            img_f = np.fliplr(img_f).copy()
            lbs_f = fliplr_labels(lbs_f)
        p4 = make_canvas_panel(img_f, lbs_f, n_orig,
                               f"FULL ({imgsz}x{imgsz})",
                               f"obj={len(lbs_f)} flip={flip_f}")

        # ── Composite 2×2 ────────────────────────────────────────────
        gap = 4
        # All panels resized to PANEL_H height
        def resize_h(img, th):
            sw = int(img.shape[1] * th / img.shape[0])
            return cv2.resize(img, (sw, th), interpolation=cv2.INTER_LINEAR)

        p1r = resize_h(p1, PANEL_H)
        p2r = resize_h(p2, PANEL_H)
        p3r = resize_h(p3, PANEL_H)
        p4r = resize_h(p4, PANEL_H)

        col0_w = max(p1r.shape[1], p3r.shape[1])
        col1_w = max(p2r.shape[1], p4r.shape[1])
        row_w = col0_w + gap + col1_w
        total_h = PANEL_H * 2 + gap

        def pad_to_w(img, tw):
            h, w = img.shape[:2]
            if w >= tw:
                return img
            out = np.full((h, tw, 3), 32, dtype=np.uint8)
            out[:, :w] = img
            return out

        p1r = pad_to_w(p1r, col0_w)
        p3r = pad_to_w(p3r, col0_w)
        p2r = pad_to_w(p2r, col1_w)
        p4r = pad_to_w(p4r, col1_w)

        composite = np.full((total_h, row_w, 3), 32, dtype=np.uint8)

        # Row 0: p1 | p2
        composite[:PANEL_H, :col0_w] = p1r
        composite[:PANEL_H, col0_w + gap:col0_w + gap + col1_w] = p2r

        # Row 1: p3 | p4
        composite[PANEL_H + gap:PANEL_H + gap + PANEL_H, :col0_w] = p3r
        composite[PANEL_H + gap:PANEL_H + gap + PANEL_H, col0_w + gap:col0_w + gap + col1_w] = p4r

        # Labels
        desc = f"{fname} | orig={n_orig} | imgsz={imgsz}"
        cv2.putText(composite, desc, (8, total_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

        out_path = out_dir / f"{stem}_4panel.jpg"
        cv2.imwrite(str(out_path), composite)
        print(f"  [{img_idx + 1}/{len(selected)}] {fname}  "
              f"orig={n_orig}  → {out_path.name}")

    print(f"\nDone. {len(selected)} composites saved to {out_dir}/")


if __name__ == "__main__":
    main()
