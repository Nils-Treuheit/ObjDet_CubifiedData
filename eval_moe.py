#!/usr/bin/env python3
"""Evaluate trained MoE OBB YOLO26 on COCO+DOTAv1 validation set."""

import argparse
import random
import sys
import time
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from datasets.cube_augmenter import OnTheFlyCubeAugmentation
from models.losses import BalancedFocalOBBLoss
from models.moe_model import MoEYOLO
from ultralytics.utils.loss import E2ELoss, make_anchors
from ultralytics.utils.ops import xywhr2xyxyxyxy, xyxyxyxy2xywhr
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.tal import dist2rbox

# ---------------------------------------------------------------------------
# Dataset construction (same as train_moe.py)
# ---------------------------------------------------------------------------

DOTA_CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool",
]
DOTA_NAME_TO_ID = {n: i for i, n in enumerate(DOTA_CLASSES)}
DOTA_OFFSET = 80

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

CUBE_CLASS_NAMES = [
    "0_B", "0_W", "1_B", "1_W", "2_B", "2_W", "3_B", "3_W", "4_B", "4_W",
    "5_B", "5_W", "6_B", "6_W", "7_B", "7_W", "8_B", "8_W", "9_B", "9_W",
    "A_B", "A_W", "B_B", "B_W", "C_B", "C_W", "D_B", "D_W", "E_B", "E_W",
    "F_B", "F_W", "G_B", "G_W", "H_B", "H_W", "I_B", "I_W", "J_B", "J_W",
    "K_B", "K_W", "L_B", "L_W", "M_B", "M_W", "N_B", "N_W", "O_B", "O_W",
    "P_B", "P_W", "Q_B", "Q_W", "R_B", "R_W", "S_B", "S_W", "T_B", "T_W",
    "U_B", "U_W", "V_B", "V_W", "W_B", "W_W",
]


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


def build_image_list(coco_cfg, dota_cfg, val_only=False):
    """Build list of val image records (same as train_moe's build_image_list)."""
    records = []
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    data_root = Path(coco_cfg.get("path", "."))
    split_key = "val" if val_only else "train"
    img_dir = data_root / f"{split_key}2017"
    ann_path = data_root / "annotations" / f"instances_{split_key}2017.json"
    if img_dir.exists() and ann_path.exists():
        name_to_id, id_to_img, img_to_anns, cat_map = _load_coco_json_labels(str(ann_path))
        count = 0
        for im_file in sorted(img_dir.iterdir()):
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
                else:
                    x1_n, y1_n = x / w, y / h
                    x2_n, y2_n = (x + bw) / w, y / h
                    x3_n, y3_n = (x + bw) / w, (y + bh) / h
                    x4_n, y4_n = x / w, (y + bh) / h
                    box = np.array([[x1_n, y1_n], [x2_n, y2_n], [x3_n, y3_n], [x4_n, y4_n]])
                obb_rows.append([float(cls_id), box[0,0], box[0,1], box[1,0], box[1,1],
                                 box[2,0], box[2,1], box[3,0], box[3,1]])
            if obb_rows:
                records.append({
                    "im_file": str(im_file),
                    "img_h": h, "img_w": w,
                    "obb_labels": np.array(obb_rows, dtype=np.float32),
                })
                count += 1
        print(f"[COCO] {count} images")

    dota_root = Path(dota_cfg.get("path", "."))
    dota_split = dota_cfg.get("val", "val/images")
    dota_img_dir = dota_root / dota_split
    if "train" in dota_split:
        dota_ann_sub = "train"
    elif "val" in dota_split:
        dota_ann_sub = "val"
    else:
        dota_ann_sub = "val"
    dota_ann = dota_root / dota_ann_sub / "annotations" / "version1.0"
    if dota_img_dir.exists() and dota_ann.exists():
        img_to_anns = _load_dota_txt_labels(dota_ann)
        count = 0
        for im_file in sorted(dota_img_dir.iterdir()):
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
                obb_rows.append([float(cls_id), x1/w, y1/h, x2/w, y2/h,
                                 x3/w, y3/h, x4/w, y4/h])
            if obb_rows:
                records.append({
                    "im_file": str(im_file),
                    "img_h": h, "img_w": w,
                    "obb_labels": np.array(obb_rows, dtype=np.float32),
                })
                count += 1
        print(f"[DOTA] {count} images")

    print(f"[Total] {len(records)} images")
    return records


def build_cached_image_list(coco_cfg, dota_cfg, val_only=False, cache_dir="datasets/.cache", rebuild=False):
    """Build or load cached validation image list."""
    import hashlib
    import pickle

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coco_path = Path(coco_cfg.get("path", "."))
    dota_path = Path(dota_cfg.get("path", "."))
    split = "val" if val_only else "train"
    key_str = f"{coco_path.resolve()}:{dota_path.resolve()}:{split}"
    cache_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]
    cache_path = cache_dir / f"joint_records_{cache_hash}.pkl"

    if cache_path.exists() and not rebuild:
        print(f"[Setup] Loading cached records from {cache_path}...", end="", flush=True)
        t0 = time.time()
        with open(cache_path, "rb") as f:
            records = pickle.load(f)
        print(f"\r[Setup] Loaded {len(records)} cached records ({time.time()-t0:.1f}s)")
        return records

    print(f"[Setup] Building records (cache miss)...")
    records = build_image_list(coco_cfg, dota_cfg, val_only=val_only)
    t0 = time.time()
    with open(cache_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[Setup] Cached {len(records)} records to {cache_path} ({time.time()-t0:.1f}s)")
    return records


# ---------------------------------------------------------------------------
# Dataset (simplified, eval only — no augmentation)
# ---------------------------------------------------------------------------

class MoEEvalDataset(Dataset):
    """Validation dataset with optional cube augmentation."""

    def __init__(self, records, imgsz=640, cube_aug=None):
        self.records = records
        self.imgsz = imgsz
        self.cube_aug = cube_aug

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = cv2.imread(rec["im_file"])
        if img is None:
            raise FileNotFoundError(f"Cannot read {rec['im_file']}")
        h, w = img.shape[:2]

        labels9 = rec["obb_labels"].copy()
        n_orig = len(labels9)

        # Apply cube augmentation (may add cube labels)
        if self.cube_aug is not None:
            img, labels9 = self.cube_aug(img, labels9)

        n_aug = len(labels9)
        has_cubes = n_aug > n_orig

        # Letterbox
        img_resized, scale, pad = self._letterbox(img, self.imgsz)
        new_w, new_h = int(w * scale), int(h * scale)
        pad_w, pad_h = pad

        # Adjust labels (all at once, then split)
        labels9 = self._adjust_labels(labels9, w, h, new_w, new_h, pad_w, pad_h, scale)

        img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0)

        # Separate normal (first n_orig) from cube labels (remaining)
        orig_9 = labels9[:n_orig]
        cube_9 = labels9[n_orig:] if has_cubes else np.empty((0, 9), dtype=np.float32)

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
            "orig_hw": (h, w),
            "scale": scale,
            "pad": pad,
        }

    def _letterbox(self, img, target_sz):
        h, w = img.shape[:2]
        scale = target_sz / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (target_sz - new_w) // 2
        pad_h = (target_sz - new_h) // 2
        canvas = np.full((target_sz, target_sz, 3), 114, dtype=np.uint8)
        canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        return canvas, scale, (pad_w, pad_h)

    def _adjust_labels(self, labels9, orig_w, orig_h, new_w, new_h, pad_w, pad_h, scale):
        if len(labels9) == 0:
            return labels9
        adjusted = labels9.copy()
        for i in range(4):
            adjusted[:, 1 + i*2] = labels9[:, 1 + i*2] * orig_w * scale + pad_w
            adjusted[:, 2 + i*2] = labels9[:, 2 + i*2] * orig_h * scale + pad_h
        target_sz = self.imgsz
        adjusted[:, 1::2] /= target_sz
        adjusted[:, 2::2] /= target_sz
        return adjusted

    def _to_xywhr(self, labels9):
        if len(labels9) == 0:
            return np.empty((0, 5), dtype=np.float32)
        corners = labels9[:, 1:].reshape(-1, 8).astype(np.float32)
        with torch.no_grad():
            xywhr = xyxyxyxy2xywhr(torch.from_numpy(corners)).numpy()
        return xywhr


def eval_collate(batch):
    imgs = torch.stack([b["img"] for b in batch], 0)

    # Normal labels
    normal_cls_list, normal_bboxes_list, normal_batch_idx = [], [], []
    for i, b in enumerate(batch):
        nc = b["normal_cls"].shape[0]
        if nc > 0:
            normal_cls_list.append(b["normal_cls"])
            normal_bboxes_list.append(b["normal_bboxes"])
            normal_batch_idx.append(torch.full((nc,), i, dtype=torch.long))

    # Cube labels
    cube_cls_list, cube_bboxes_list, cube_batch_idx = [], [], []
    for i, b in enumerate(batch):
        if b["has_cubes"].item() > 0.5:
            cc = b["cube_cls"].shape[0]
            if cc > 0:
                cube_cls_list.append(b["cube_cls"])
                cube_bboxes_list.append(b["cube_bboxes"])
                cube_batch_idx.append(torch.full((cc,), i, dtype=torch.long))

    return {
        "img": imgs,
        "normal_cls": torch.cat(normal_cls_list, 0) if normal_cls_list else torch.zeros((0, 1)),
        "normal_bboxes": torch.cat(normal_bboxes_list, 0) if normal_bboxes_list else torch.zeros((0, 5)),
        "normal_batch_idx": torch.cat(normal_batch_idx, 0) if normal_batch_idx else torch.zeros((0,), dtype=torch.long),
        "cube_cls": torch.cat(cube_cls_list, 0) if cube_cls_list else torch.zeros((0, 1)),
        "cube_bboxes": torch.cat(cube_bboxes_list, 0) if cube_bboxes_list else torch.zeros((0, 5)),
        "cube_batch_idx": torch.cat(cube_batch_idx, 0) if cube_batch_idx else torch.zeros((0,), dtype=torch.long),
        "has_cubes": torch.stack([b["has_cubes"] for b in batch], 0),
        "meta": batch,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class OBBMetrics:
    def __init__(self, iou_threshs=None):
        self.iou_threshs = iou_threshs or [0.50, 0.75]
        self.reset()

    def reset(self):
        self.tp = {}  # class -> list of lists per iou_thresh
        self.fp = {}
        self.scores = {}
        self.num_gt = {}

    def add_batch(self, pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, img_id):
        """pred_boxes: (N,5) xywhr, pred_scores: (N,), pred_cls: (N,)
           gt_boxes: (M,5) xywhr, gt_cls: (M,)"""
        for c in np.unique(np.concatenate([pred_cls, gt_cls]) if len(gt_cls) > 0 else pred_cls):
            c = int(c)
            if c not in self.tp:
                self.tp[c] = [[] for _ in self.iou_threshs]
                self.fp[c] = [[] for _ in self.iou_threshs]
                self.scores[c] = []
                self.num_gt[c] = 0

        for c in gt_cls:
            c = int(c)
            self.num_gt[c] = self.num_gt.get(c, 0) + 1

        if len(pred_boxes) == 0:
            return

        for i, iou_thr in enumerate(self.iou_threshs):
            dets = self._match_detections(pred_boxes, pred_scores, pred_cls,
                                          gt_boxes, gt_cls, iou_thr)
            for c_str, tp_flag, score in dets:
                c = int(c_str)
                self.tp[c][i].append(tp_flag)
                self.fp[c][i].append(1 - tp_flag)
                if i == 0:
                    self.scores[c].append(score)

    def _match_detections(self, pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, iou_thr):
        """Match predictions to ground truth greedily."""
        if len(pred_boxes) == 0 or len(gt_boxes) == 0:
            return []

        pred_cls_np = pred_cls if isinstance(pred_cls, np.ndarray) else pred_cls.numpy()
        gt_cls_np = gt_cls if isinstance(gt_cls, np.ndarray) else gt_cls.numpy()

        # Sort by confidence descending
        order = np.argsort(-pred_scores if isinstance(pred_scores, np.ndarray) else pred_scores.numpy())
        pred_boxes = pred_boxes[order]
        pred_cls_np = pred_cls_np[order]
        pred_scores_arr = (pred_scores if isinstance(pred_scores, np.ndarray) else pred_scores.numpy())[order]

        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        results = []

        pred_boxes_t = torch.from_numpy(pred_boxes).float() if isinstance(pred_boxes, np.ndarray) else pred_boxes.float()
        gt_boxes_t = torch.from_numpy(gt_boxes).float() if isinstance(gt_boxes, np.ndarray) else gt_boxes.float()

        for pi in range(len(pred_boxes)):
            pc = pred_cls_np[pi]
            # Only consider same-class GT
            same_class = gt_cls_np == pc
            if not same_class.any():
                results.append((pc, 0, pred_scores_arr[pi]))
                continue

            idx = np.where(same_class)[0]
            ious = batch_probiou(gt_boxes_t[idx], pred_boxes_t[pi:pi+1]).squeeze(-1).numpy()

            best_i = np.argmax(ious)
            best_iou = ious[best_i]

            if best_iou >= iou_thr and not gt_matched[idx[best_i]]:
                gt_matched[idx[best_i]] = True
                results.append((pc, 1, pred_scores_arr[pi]))
            else:
                results.append((pc, 0, pred_scores_arr[pi]))

        return results

    def compute_ap(self):
        aps = {}
        precisions, recalls = [], []
        for c, c_tp in self.tp.items():
            c_precisions = []
            c_recalls = []
            for i in range(len(self.iou_threshs)):
                tp_list = np.array(c_tp[i], dtype=np.float64)
                fp_list = np.array(self.fp[c][i], dtype=np.float64)
                if len(tp_list) == 0:
                    precisions.append(0.0)
                    recalls.append(0.0)
                    continue
                # Sort by confidence descending (scores are already in order from _match_detections)
                tp_cum = np.cumsum(tp_list)
                fp_cum = np.cumsum(fp_list)
                n_gt = max(self.num_gt.get(c, 0), 1)
                precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-10)
                recall = tp_cum / n_gt
                # AP: area under precision-recall curve
                ap = 0.0
                for t in np.arange(0, 1.1, 0.1):
                    p = precision[recall >= t].max() if recall.any() and recall.max() >= t else 0.0
                    ap += p / 11
                c_precisions.append(precision[-1] if len(precision) > 0 else 0.0)
                c_recalls.append(recall[-1] if len(recall) > 0 else 0.0)
                aps[(c, self.iou_threshs[i])] = ap
            precisions.append(np.mean(c_precisions) if c_precisions else 0.0)
            recalls.append(np.mean(c_recalls) if c_recalls else 0.0)
        return aps, precisions, recalls

    def get_summary(self):
        aps, _, _ = self.compute_ap()
        class_aps = {}
        for (c, iou), ap in aps.items():
            if c not in class_aps:
                class_aps[c] = {}
            class_aps[c][iou] = ap

        result = {}
        for c, iou_dict in class_aps.items():
            ap50 = iou_dict.get(0.50, 0.0)
            ap75 = iou_dict.get(0.75, 0.0)
            result[c] = {"AP50": ap50, "AP75": ap75, "num_gt": self.num_gt.get(c, 0)}

        return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate MoE OBB YOLO26")
    parser.add_argument("--data", type=str, default="data/coco.yaml")
    parser.add_argument("--dota-data", type=str, default="data/dota.yaml")
    parser.add_argument("--weights", type=str, default="models/yolo26m.pt")
    parser.add_argument("--checkpoint", type=str, default="runs/moe/moe_100ep/weights/last.pt",
                        help="MoE checkpoint to evaluate")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--num-val", type=int, default=None,
                        help="Limit validation set size (for quick tests)")
    parser.add_argument("--cube-dir", type=str, default=None,
                        help="Cube dataset directory (for evaluation with cube augmentation)")
    parser.add_argument("--cube-p", type=float, default=1.0,
                        help="Cube augmentation probability (default 1.0 for eval)")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="Force rebuild cached dataset")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device: {device}")

    # Load data configs
    print("[Setup] Loading data configs...", end="", flush=True)
    t_data = time.time()
    coco_cfg = yaml.safe_load(open(args.data))
    dota_cfg = yaml.safe_load(open(args.dota_data))
    print(f"\r[Setup] Data configs loaded ({time.time()-t_data:.1f}s)")

    # Build image list (validation split)
    print("[Setup] Building validation image list...", end="", flush=True)
    t_list = time.time()
    all_records = build_cached_image_list(coco_cfg, dota_cfg, val_only=True, rebuild=args.rebuild_cache)
    if args.num_val and args.num_val < len(all_records):
        random.shuffle(all_records)
        all_records = all_records[:args.num_val]
    print(f"\r[Setup] Validation set: {len(all_records)} images ({time.time()-t_list:.1f}s)")

    # Cube augmenter
    cube_aug = None
    if args.cube_dir:
        print("[Setup] Initializing cube augmenter...", end="", flush=True)
        t_cube = time.time()
        from datasets.cube_augmenter import OnTheFlyCubeAugmentation
        cube_aug = OnTheFlyCubeAugmentation(
            dice_root_dir=args.cube_dir,
            class_offset=0,
            obb_mode=True,
            p=args.cube_p,
        )
        print(f"\r[Setup] Cube augmentation ready: {len(cube_aug.available_cube_ids)} cube classes, p={args.cube_p} ({time.time()-t_cube:.1f}s)")

    # Dataset & loader
    print("[Setup] Creating dataset...", end="", flush=True)
    t_ds = time.time()
    val_ds = MoEEvalDataset(all_records, imgsz=args.imgsz, cube_aug=cube_aug)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=eval_collate,
        pin_memory=True,
    )
    print(f"\r[Setup] Dataset created ({time.time()-t_ds:.1f}s)")

    # Load model
    print(f"[Setup] Loading checkpoint: {args.checkpoint}...", end="", flush=True)
    t_model = time.time()
    moe_model, ckpt_epoch, best_gate_acc = MoEYOLO.from_checkpoint(
        args.weights, args.checkpoint,
        nc_normal=95, nc_cube=66, device=device,
    )
    print(f"\r[Setup] Checkpoint loaded: epoch={ckpt_epoch}, gate_acc={best_gate_acc:.4f} ({time.time()-t_model:.1f}s)")
    moe_model.eval()

    # Loss setup
    print("[Setup] Building loss functions...", end="", flush=True)
    t_loss = time.time()
    normal_loss_model = moe_model.get_loss_model("normal")
    cube_loss_model = moe_model.get_loss_model("cube")
    normal_criterion = E2ELoss(normal_loss_model, loss_fn=BalancedFocalOBBLoss)
    cube_criterion = E2ELoss(cube_loss_model, loss_fn=BalancedFocalOBBLoss)
    print(f"\r[Setup] Loss functions ready ({time.time()-t_loss:.1f}s)")
    print(f"[Start] Evaluation begins — {len(val_loader)} batches, {len(all_records)} images")

    # Evaluation
    total_normal_loss = 0.0
    total_cube_loss = 0.0
    total_gate_loss = 0.0
    gate_correct = 0
    gate_total = 0
    num_batches = 0
    n_images = 0
    n_normal_det = 0
    n_cube_det = 0

    # Detection metrics
    normal_metrics = OBBMetrics(iou_threshs=[0.50, 0.75])
    cube_metrics = OBBMetrics(iou_threshs=[0.50, 0.75])

    print("Running evaluation...")
    t0 = time.time()
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(val_loader):
            imgs = batch_data["img"].to(device).float()
            batch_meta = batch_data["meta"]
            batch_n = imgs.shape[0]

            # GT for normal head
            gt_cls = batch_data["normal_cls"].to(device, dtype=torch.float32)
            gt_bboxes = batch_data["normal_bboxes"].to(device, dtype=torch.float32)
            gt_batch_idx = batch_data["normal_batch_idx"].to(device)

            # GT for cube head
            cube_gt_cls = batch_data["cube_cls"].to(device, dtype=torch.float32)
            cube_gt_bboxes = batch_data["cube_bboxes"].to(device, dtype=torch.float32)
            cube_gt_batch_idx = batch_data["cube_batch_idx"].to(device)

            # Gate targets
            gate_targets = batch_data["has_cubes"].to(device).view(-1, 1)

            # Loss computation (use train mode forward)
            moe_model.train()
            train_preds = moe_model(imgs)

            normal_batch_gpu = {
                "img": imgs,
                "cls": gt_cls, "bboxes": gt_bboxes, "batch_idx": gt_batch_idx,
            }
            normal_loss_val, _ = normal_criterion(train_preds["normal"], normal_batch_gpu)
            total_normal_loss += normal_loss_val.sum().item()

            if cube_gt_cls.shape[0] > 0:
                cube_batch_gpu = {
                    "img": imgs,
                    "cls": cube_gt_cls, "bboxes": cube_gt_bboxes, "batch_idx": cube_gt_batch_idx,
                }
                cube_loss_val, _ = cube_criterion(train_preds["cube"], cube_batch_gpu)
                total_cube_loss += cube_loss_val.sum().item()

            gate_loss = nn.BCEWithLogitsLoss()(train_preds["gate_logit"], gate_targets)
            total_gate_loss += gate_loss.item()

            # Gate accuracy
            gate_pred = (train_preds["gate_logit"].sigmoid() > 0.5).float()
            gate_correct += (gate_pred == gate_targets).sum().item()
            gate_total += gate_targets.shape[0]

            moe_model.eval()

            # Decode predictions using dist2rbox for correct rotated centers
            feats = moe_model.forward_features(imgs)
            normal_out = moe_model.normal_head(feats)
            cube_out = moe_model.cube_head(feats)

            # Get raw preds dict from eval output (y, preds)
            if isinstance(normal_out, tuple):
                _, normal_raw = normal_out
            else:
                normal_raw = None

            if isinstance(cube_out, tuple):
                _, cube_raw = cube_out
            else:
                cube_raw = None

            def decode_head(raw_preds, head, conf_thresh, max_det=300):
                """Decode OBB boxes from raw head outputs using dist2rbox.
                Returns: (boxes_xywhr_norm, scores, classes) per-image lists.
                """
                if raw_preds is None:
                    return [np.empty((0, 5))] * batch_n, [np.empty((0,))] * batch_n, [np.empty((0,), dtype=int)] * batch_n

                # raw_preds is {"one2many": ..., "one2one": ...}
                one2one = raw_preds["one2one"]
                box_dist = one2one["boxes"]  # (B, 4*reg_max, na)
                scores = one2one["scores"]  # (B, nc, na)
                angle = one2one["angle"]  # (B, 1, na)
                feat_list = one2one["feats"]

                B = box_dist.shape[0]
                na = box_dist.shape[-1]
                reg_max = head.reg_max

                # Apply DFL: softmax + matmul with proj
                box_dist = box_dist.permute(0, 2, 1).contiguous()  # (B, na, 4*rm)
                box_dist = box_dist.view(B, na, 4, reg_max).softmax(-1)
                proj = torch.arange(reg_max, dtype=box_dist.dtype, device=box_dist.device)
                pred_dist = box_dist.matmul(proj)  # (B, na, 4)

                # Anchors
                anchor_points, stride_tensor = make_anchors(feat_list, head.stride, 0.5)
                # anchor_points: (na, 2)

                # Decode using dist2rbox → (B, na, 4) = [cx, cy, w, h] in pixel coords * stride
                pred_angle = angle.permute(0, 2, 1).contiguous()  # (B, na, 1)
                decoded = dist2rbox(pred_dist, pred_angle, anchor_points)  # (B, na, 4)
                decoded = decoded * stride_tensor  # back to pixel coords
                # xywhr: (B, na, 5) [cx, cy, w, h, angle] in pixel coords
                xywhr_px = torch.cat([decoded, pred_angle], dim=-1)

                # Scores
                scores_sig = scores.sigmoid().permute(0, 2, 1).contiguous()  # (B, na, nc)

                # Per-image processing
                out_boxes, out_scores, out_classes = [], [], []
                for b in range(B):
                    # For end2end, use max score per anchor
                    max_scores, max_cls = scores_sig[b].max(dim=-1)  # (na,)
                    mask = max_scores > conf_thresh
                    if not mask.any():
                        out_boxes.append(np.empty((0, 5)))
                        out_scores.append(np.empty((0,)))
                        out_classes.append(np.empty((0,), dtype=int))
                        continue
                    sel_boxes = xywhr_px[b, mask].cpu().numpy()
                    sel_scores = max_scores[mask].cpu().numpy()
                    sel_cls = max_cls[mask].cpu().numpy()

                    # Sort by score descending, take top-k
                    order = np.argsort(-sel_scores)[:max_det]
                    out_boxes.append(sel_boxes[order])
                    out_scores.append(sel_scores[order])
                    out_classes.append(sel_cls[order])
                return out_boxes, out_scores, out_classes

            normal_boxes, normal_scores, normal_classes = decode_head(normal_raw, moe_model.normal_head, args.conf)
            cube_boxes, cube_scores, cube_classes = decode_head(cube_raw, moe_model.cube_head, args.conf)

            # Per-image processing
            for b in range(batch_n):
                meta = batch_meta[b]
                orig_h, orig_w = meta["orig_hw"]
                scale = meta["scale"]
                pad_w, pad_h = meta["pad"]

                # ----- Normal head vs normal GT -----
                nd_boxes_px = normal_boxes[b]
                nd_conf = normal_scores[b]
                nd_cls = normal_classes[b]

                if len(nd_boxes_px) > 0:
                    nd_boxes_px[:, 0] = (nd_boxes_px[:, 0] - pad_w) / scale
                    nd_boxes_px[:, 1] = (nd_boxes_px[:, 1] - pad_h) / scale
                    nd_boxes_px[:, 2] = nd_boxes_px[:, 2] / scale
                    nd_boxes_px[:, 3] = nd_boxes_px[:, 3] / scale
                    nd_boxes_norm = nd_boxes_px.copy()
                    nd_boxes_norm[:, 0] /= orig_w
                    nd_boxes_norm[:, 1] /= orig_h
                    nd_boxes_norm[:, 2] /= orig_w
                    nd_boxes_norm[:, 3] /= orig_h
                    n_normal_det += len(nd_boxes_norm)

                img_mask = gt_batch_idx.cpu().numpy() == b
                gtc = gt_cls[img_mask].cpu().numpy()
                gtb = gt_bboxes[img_mask].cpu().numpy()
                if len(nd_boxes_px) > 0 or len(gtc) > 0:
                    normal_metrics.add_batch(
                        nd_boxes_norm if len(nd_boxes_px) > 0 else np.empty((0, 5)),
                        nd_conf if len(nd_boxes_px) > 0 else np.empty((0,)),
                        nd_cls if len(nd_boxes_px) > 0 else np.empty((0,), dtype=int),
                        gtb[:, :5] if len(gtb) > 0 else np.empty((0, 5)),
                        gtc.flatten() if len(gtc) > 0 else np.empty((0,)),
                        b + batch_idx * batch_n,
                    )

                # ----- Cube head vs cube GT -----
                cd_boxes_px = cube_boxes[b]
                cd_conf = cube_scores[b]
                cd_cls = cube_classes[b]

                if len(cd_boxes_px) > 0:
                    cd_boxes_px[:, 0] = (cd_boxes_px[:, 0] - pad_w) / scale
                    cd_boxes_px[:, 1] = (cd_boxes_px[:, 1] - pad_h) / scale
                    cd_boxes_px[:, 2] = cd_boxes_px[:, 2] / scale
                    cd_boxes_px[:, 3] = cd_boxes_px[:, 3] / scale
                    cd_boxes_norm = cd_boxes_px.copy()
                    cd_boxes_norm[:, 0] /= orig_w
                    cd_boxes_norm[:, 1] /= orig_h
                    cd_boxes_norm[:, 2] /= orig_w
                    cd_boxes_norm[:, 3] /= orig_h
                    n_cube_det += len(cd_boxes_norm)
                else:
                    cd_boxes_norm = np.empty((0, 5))

                cube_img_mask = cube_gt_batch_idx.cpu().numpy() == b
                cube_gtc = cube_gt_cls[cube_img_mask].cpu().numpy()
                cube_gtb = cube_gt_bboxes[cube_img_mask].cpu().numpy()
                if len(cd_boxes_px) > 0 or len(cube_gtc) > 0:
                    cube_metrics.add_batch(
                        cd_boxes_norm if len(cd_boxes_px) > 0 else np.empty((0, 5)),
                        cd_conf if len(cd_boxes_px) > 0 else np.empty((0,)),
                        cd_cls if len(cd_boxes_px) > 0 else np.empty((0,), dtype=int),
                        cube_gtb[:, :5] if len(cube_gtb) > 0 else np.empty((0, 5)),
                        cube_gtc.flatten() if len(cube_gtc) > 0 else np.empty((0,)),
                        b + batch_idx * batch_n,
                    )

            num_batches += 1
            n_images += batch_n

            if (batch_idx + 1) % 100 == 0:
                elapsed = time.time() - t0
                imgs_per_sec = n_images / max(elapsed, 1e-6)
                eta = (len(val_loader) - (batch_idx + 1)) * (elapsed / (batch_idx + 1))
                print(f"\r  batch {batch_idx+1}/{len(val_loader)} | "
                      f"{n_images} img | {elapsed:.0f}s | "
                      f"{imgs_per_sec:.1f} img/s | ETA {eta:.0f}s            ")
            elif (batch_idx + 1) % 10 == 0:
                print(f"\r  Processing batch {batch_idx+1}/{len(val_loader)} ({n_images}/{len(all_records)} images)...", end="", flush=True)

    elapsed = time.time() - t0

    elapsed = time.time() - t0

    # Compute metrics
    normal_summary = normal_metrics.get_summary()
    cube_summary = cube_metrics.get_summary()

    # Subset definitions
    coco_ids = list(range(80))
    dota_ids = list(range(80, 95))
    cube_ids = list(range(66))

    # Reporting
    print()
    print("=" * 70)
    print("  MoE OBB YOLO26 — Evaluation Results")
    print("=" * 70)
    print()
    print(f"  Checkpoint:     {args.checkpoint}")
    print(f"  Epoch:          {ckpt_epoch}")
    print(f"  Validation set: {n_images} images ({num_batches} batches)")
    print(f"  Time:           {elapsed:.1f}s")
    print()

    # Losses
    avg_norm = total_normal_loss / max(num_batches, 1)
    avg_cube = total_cube_loss / max(num_batches, 1)
    avg_gate = total_gate_loss / max(num_batches, 1)
    print(f"  Losses:")
    print(f"    Normal head:  {avg_norm:.4f}")
    print(f"    Cube head:    {avg_cube:.4f}")
    print(f"    Gate:         {avg_gate:.4f}")
    gate_acc = gate_correct / max(gate_total, 1)
    print(f"  Gate accuracy: {gate_acc:.4f} ({gate_correct}/{gate_total})")
    print()

    # Detection summary
    print(f"  Detections:")
    print(f"    Normal head:  {n_normal_det} total ({n_normal_det/max(n_images,1):.2f}/img)")
    print(f"    Cube head:    {n_cube_det} total ({n_cube_det/max(n_images,1):.2f}/img)")
    print()

    # Subset AP
    print(f"  {'Subset':<20}  {'AP50':<8}  {'AP75':<8}  {'Objects':<8}")
    print(f"  {'-'*48}")

    def print_subset(name, class_ids, summary, num_gt_dict):
        vals = []
        for c in class_ids:
            ap50 = summary.get(c, {}).get("AP50", 0.0)
            if c in summary:
                vals.append(ap50)
            elif c in num_gt_dict and num_gt_dict[c] > 0:
                vals.append(0.0)
        vals75 = [summary.get(c, {}).get("AP75", 0.0) for c in class_ids if c in summary]
        n_gt = sum(num_gt_dict.get(c, 0) for c in class_ids)
        ap50 = np.mean(vals) if vals else 0.0
        ap75 = np.mean(vals75) if vals75 else 0.0
        print(f"  {name:<20}  {ap50:<8.4f}  {ap75:<8.4f}  {n_gt:<8}")
        return ap50, ap75

    ap50_normal_coco, _ = print_subset("Normal (COCO 0-79)", coco_ids, normal_summary, normal_metrics.num_gt)
    ap50_normal_dota, _ = print_subset("Normal (DOTA 80-94)", dota_ids, normal_summary, normal_metrics.num_gt)
    ap50_normal_all, _ = print_subset("Normal (All 0-94)", list(range(95)), normal_summary, normal_metrics.num_gt)
    if args.cube_dir:
        ap50_cube, _ = print_subset("Cubes (0-65)", cube_ids, cube_summary, cube_metrics.num_gt)
    else:
        print(f"  {'Cubes (0-65)':<20}  {'N/A':<8}  {'N/A':<8}  {'N/A':<8}")
    print()

    # Top classes
    print("  Top-10 normal classes by AP50:")
    sorted_normal = sorted(
        [(c, v.get("AP50", 0.0), v.get("num_gt", 0))
         for c, v in normal_summary.items() if c in coco_ids or c in dota_ids],
        key=lambda x: -x[1],
    )[:10]
    for c, ap50, ngt in sorted_normal:
        if c < 80:
            name = COCO_CLASSES[c] if c < len(COCO_CLASSES) else f"coco_{c}"
        else:
            name = DOTA_CLASSES[c - DOTA_OFFSET] if c - DOTA_OFFSET < len(DOTA_CLASSES) else f"dota_{c}"
        print(f"    {c:3d} {name:<20} AP50={ap50:.4f}  GT={ngt}")
    print()

    if args.cube_dir:
        print("  Top-10 cube classes by AP50:")
        sorted_cube = sorted(
            [(c, v.get("AP50", 0.0), v.get("num_gt", 0))
             for c, v in cube_summary.items()],
            key=lambda x: -x[1],
        )[:10]
        for c, ap50, ngt in sorted_cube:
            name = CUBE_CLASS_NAMES[c] if c < len(CUBE_CLASS_NAMES) else f"cube_{c}"
            print(f"    {c:3d} {name:<6} AP50={ap50:.4f}  GT={ngt}")
        print()

    print("=" * 70)


if __name__ == "__main__":
    main()
