#!/usr/bin/env python3
"""
Evaluate YOLO26 OBB on COCO + DOTAv1 + cubes.

Three modes via --arch (matching train.py):
  standard  Delegates to ultralytics' model.val().
            Single dataset source, standard metrics.
  unified   Single-head model (SingleHeadOBB, 161 cls).
            Decodes from the single head, computes per-class AP.
  moe       Dual-head model (MoEYOLO, normal + cube heads + gate).
            Decodes both heads independently, merges results, computes AP
            across all 161 classes.  The gate is NOT used for filtering;
            both heads' predictions are merged for evaluation.

Why merge both heads for MoE eval instead of using the gate?
  The gate is an image-level binary classifier (normal-only vs has-cubes).
  A false-negative gate (predicts "normal" for a cube image) would discard
  all cube detections.  Decoding both heads independently and merging gives
  an upper bound on detection performance.  For production inference, you
  would apply the gate to save compute by running only one head.
"""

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
from models.moe_model import SingleHeadOBB, MoEYOLO, LossModel
from models.fused_model import FusedYOLO
from ultralytics import YOLO
from ultralytics.utils import IterableSimpleNamespace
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
    """Validation dataset with optional cube augmentation (single unified labels)."""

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

        # Apply cube augmentation
        if self.cube_aug is not None:
            img, labels9 = self.cube_aug(img, labels9)

        # Letterbox
        img_resized, scale, pad = self._letterbox(img, self.imgsz)
        new_w, new_h = int(w * scale), int(h * scale)
        pad_w, pad_h = pad

        labels9 = self._adjust_labels(labels9, w, h, new_w, new_h, pad_w, pad_h, scale)

        img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0)

        bboxes = self._to_xywhr(labels9) if len(labels9) > 0 else np.empty((0, 5), dtype=np.float32)
        cls = labels9[:, 0:1].copy() if len(labels9) > 0 else np.empty((0, 1), dtype=np.float32)

        return {
            "img": img_tensor,
            "cls": torch.from_numpy(cls),
            "bboxes": torch.from_numpy(bboxes),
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
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint to evaluate (if None, uses fresh weights)")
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
    parser.add_argument("--arch", type=str, default="unified", choices=["standard", "unified", "moe", "fused"],
                        help="Model architecture: unified (single head), moe (dual heads + gate), or fused (dual-backbone)")
    parser.add_argument("--weights2", type=str, default=None,
                        help="Second backbone weights for fused arch (DOTA OBB)")

    parser.add_argument("--task", type=str, default="obb", choices=["detect", "obb"],
                        help="Task type for --arch standard")
    parser.add_argument("--model", type=str, default="yolo26m",
                        help="Model name for --arch standard")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device: {device}")

    if args.arch == "standard":
        # Standard ultralytics validation
        print(f"[Setup] Running standard YOLO val with model={args.checkpoint} task={args.task}")
        model = YOLO(args.checkpoint)
        results = model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            task=args.task,
            project=args.project,
            name=args.name,
        )
        print(f"\nValidation complete. Results: {results.save_dir}")
        return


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
            class_offset=95,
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

    # ---- Model ----
    print(f"[Setup] Creating {args.arch} model from {args.weights}...", end="", flush=True)
    t_model = time.time()
    base = YOLO(args.weights)
    base_model = base.model
    base_model.args = IterableSimpleNamespace(**dict(base_model.args or {}))
    # ensure hyp params for E2ELoss (yolo26m.pt has minimal args)
    import ultralytics
    _ul_cfg = yaml.safe_load((Path(ultralytics.__file__).parent / 'cfg' / 'default.yaml').read_text())
    for _k, _v in _ul_cfg.items():
        if not hasattr(base_model.args, _k):
            setattr(base_model.args, _k, _v)
    if not hasattr(base_model.args, 'angle'):
        setattr(base_model.args, 'angle', 10.0)
    if args.arch == "unified":
        model = SingleHeadOBB(base_model, nc=161, args=base_model.args)
    elif args.arch == "fused":
        coco_weights = args.weights  # e.g. yolo26s.pt
        dota_weights = args.weights2 or "models/yolo26s-obb.pt"
        model = FusedYOLO(coco_weights=coco_weights, dota_weights=dota_weights, nc=161, args=base_model.args)
    else:
        model = MoEYOLO(base_model, nc_normal=95, nc_cube=66, args=base_model.args)
    model.to(device)
    model.bias_init()
    ckpt_epoch = -1
    ckpt_arch = args.arch
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        ckpt_epoch = ckpt.get("epoch", -1)
        ckpt_arch = ckpt.get("arch", args.arch)
        print(f"\r[Setup] Checkpoint loaded: epoch={ckpt_epoch} arch={ckpt_arch} ({time.time()-t_model:.1f}s)")
    else:
        print(f"\r[Setup] Fresh model (no checkpoint loaded) ({time.time()-t_model:.1f}s)")
    model.eval()

    # Loss setup
    print("[Setup] Building loss function...", end="", flush=True)
    t_loss = time.time()
    if args.arch in ("unified", "fused"):
        loss_model = LossModel(model.head, model.stride, model.args)
        criterion = E2ELoss(loss_model, loss_fn=BalancedFocalOBBLoss)
    else:
        loss_model_normal = LossModel(model.normal_head, model.stride, model.args)
        criterion_normal = E2ELoss(loss_model_normal, loss_fn=BalancedFocalOBBLoss)
        loss_model_cube = LossModel(model.cube_head, model.stride, model.args)
        criterion_cube = E2ELoss(loss_model_cube, loss_fn=BalancedFocalOBBLoss)
    print(f"\r[Setup] Loss function ready ({time.time()-t_loss:.1f}s)")
    print(f"[Start] Evaluation begins — {len(val_loader)} batches, {len(all_records)} images")

    # Evaluation
    total_loss = 0.0
    num_batches = 0
    n_images = 0
    n_det = 0

    # Detection metrics
    metrics = OBBMetrics(iou_threshs=[0.50, 0.75])

    def decode_head_(raw_preds, head, conf_thresh, max_det=300, class_offset=0):
        """Decode a single head's predictions. Returns boxes_px, scores, cls arrays per image."""
        if raw_preds is None:
            return [np.empty((0, 5))] * batch_n, [np.empty((0,))] * batch_n, [np.empty((0,), dtype=int)] * batch_n

        one2one = raw_preds["one2one"]
        scores = one2one["scores"]
        angle = one2one["angle"]
        B = angle.shape[0]

        # Use head's own DFL + bbox decode (handles reg_max=1 direct regression correctly)
        dbox_px = head._get_decode_boxes(one2one)  # (B, 4, na) — decoded xywh in pixels
        pred_angle = angle.permute(0, 2, 1).contiguous()  # (B, na, 1)
        # xywhr: [x_center, y_center, width, height, angle]
        xywhr_px = torch.cat([dbox_px.permute(0, 2, 1).contiguous(), pred_angle], dim=-1)

        scores_sig = scores.sigmoid().permute(0, 2, 1).contiguous()

        out_boxes, out_scores, out_classes = [], [], []
        for b in range(B):
            max_scores, max_cls = scores_sig[b].max(dim=-1)
            mask = max_scores > conf_thresh
            if not mask.any():
                out_boxes.append(np.empty((0, 5)))
                out_scores.append(np.empty((0,)))
                out_classes.append(np.empty((0,), dtype=int))
                continue
            sel_boxes = xywhr_px[b, mask].cpu().numpy()
            sel_scores = max_scores[mask].cpu().numpy()
            sel_cls = max_cls[mask].cpu().numpy() + class_offset  # offset for cube head

            order = np.argsort(-sel_scores)[:max_det]
            out_boxes.append(sel_boxes[order])
            out_scores.append(sel_scores[order])
            out_classes.append(sel_cls[order])
        return out_boxes, out_scores, out_classes

    def merge_dets(boxes_list, scores_list, cls_list):
        """Merge detections from multiple heads into single arrays."""
        merged_boxes, merged_scores, merged_cls = [], [], []
        for b in range(len(boxes_list[0])):
            boxes = np.concatenate([lst[b] for lst in boxes_list], axis=0)
            scores = np.concatenate([lst[b] for lst in scores_list], axis=0)
            cls = np.concatenate([lst[b] for lst in cls_list], axis=0).astype(int)
            # Sort by score descending
            order = np.argsort(-scores)[:args.max_det]
            merged_boxes.append(boxes[order])
            merged_scores.append(scores[order])
            merged_cls.append(cls[order])
        return merged_boxes, merged_scores, merged_cls

    print("Running evaluation...")
    t0 = time.time()
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(val_loader):
            imgs = batch_data["img"].to(device).float()
            batch_meta = batch_data["meta"]
            batch_n = imgs.shape[0]

            gt_cls = batch_data["cls"].to(device, dtype=torch.float32)
            gt_bboxes = batch_data["bboxes"].to(device, dtype=torch.float32)
            gt_batch_idx = batch_data["batch_idx"].to(device)

            # ---- Loss ----
            model.train()
            train_preds = model(imgs)
            batch_gpu = {
                "img": imgs,
                "cls": gt_cls, "bboxes": gt_bboxes, "batch_idx": gt_batch_idx,
            }
            if args.arch in ("unified", "fused"):
                loss_val, _ = criterion(train_preds, batch_gpu)
                total_loss += loss_val.sum().item()
            else:
                # MoE loss: normal + cube + gate (use training gt partition)
                gt_cls_flat = gt_cls.view(-1)
                normal_mask = gt_cls_flat < 95
                cube_mask = gt_cls_flat >= 95
                if normal_mask.any():
                    n_gpu = {k: (v[normal_mask] if k != "img" else v) for k, v in batch_gpu.items()}
                    n_gpu["cls"] = gt_cls_flat[normal_mask].unsqueeze(1)
                    n_gpu["bboxes"] = gt_bboxes[normal_mask]
                    n_gpu["batch_idx"] = gt_batch_idx[normal_mask]
                    loss_n, _ = criterion_normal(train_preds["normal"], n_gpu)
                else:
                    loss_n = torch.tensor(0.0, device=device)
                if cube_mask.any():
                    c_gpu = {k: (v[cube_mask] if k != "img" else v) for k, v in batch_gpu.items()}
                    c_gpu["cls"] = (gt_cls_flat[cube_mask] - 95).unsqueeze(1)
                    c_gpu["bboxes"] = gt_bboxes[cube_mask]
                    c_gpu["batch_idx"] = gt_batch_idx[cube_mask]
                    loss_c, _ = criterion_cube(train_preds["cube"], c_gpu)
                else:
                    loss_c = torch.tensor(0.0, device=device)
                total_loss += loss_n.sum().item() + loss_c.sum().item()
            model.eval()

            # ---- Decode ----
            if args.arch == "fused":
                feats = model.forward_features_fused(imgs)
            else:
                feats = model.forward_features(imgs)
            if args.arch in ("unified", "fused"):
                head_out = model.head(feats)
                preds_dict = head_out[1] if isinstance(head_out, (tuple, list)) else head_out
                boxes, scores, classes = decode_head_(preds_dict, model.head, args.conf)
            else:
                norm_head_out = model.normal_head(feats)
                cube_head_out = model.cube_head(feats)
                preds_n = norm_head_out[1] if isinstance(norm_head_out, (tuple, list)) else norm_head_out
                preds_c = cube_head_out[1] if isinstance(cube_head_out, (tuple, list)) else cube_head_out
                boxes_n, scores_n, cls_n = decode_head_(preds_n, model.normal_head, args.conf, class_offset=0)
                boxes_c, scores_c, cls_c = decode_head_(preds_c, model.cube_head, args.conf, class_offset=95)
                boxes, scores, classes = merge_dets([boxes_n, boxes_c], [scores_n, scores_c], [cls_n, cls_c])

            # ---- Per-image metrics ----
            for b in range(batch_n):
                meta = batch_meta[b]
                orig_h, orig_w = meta["orig_hw"]
                scale = meta["scale"]
                pad_w, pad_h = meta["pad"]

                boxes_px = boxes[b]
                conf = scores[b]
                cls = classes[b]

                if len(boxes_px) > 0:
                    boxes_px[:, 0] = (boxes_px[:, 0] - pad_w) / scale
                    boxes_px[:, 1] = (boxes_px[:, 1] - pad_h) / scale
                    boxes_px[:, 2] = boxes_px[:, 2] / scale
                    boxes_px[:, 3] = boxes_px[:, 3] / scale
                    boxes_norm = boxes_px.copy()
                    boxes_norm[:, 0] /= orig_w
                    boxes_norm[:, 1] /= orig_h
                    boxes_norm[:, 2] /= orig_w
                    boxes_norm[:, 3] /= orig_h
                    n_det += len(boxes_norm)

                img_mask = gt_batch_idx.cpu().numpy() == b
                gtc = gt_cls[img_mask].cpu().numpy()
                gtb = gt_bboxes[img_mask].cpu().numpy()
                if len(boxes_px) > 0 or len(gtc) > 0:
                    metrics.add_batch(
                        boxes_norm if len(boxes_px) > 0 else np.empty((0, 5)),
                        conf if len(boxes_px) > 0 else np.empty((0,)),
                        cls if len(boxes_px) > 0 else np.empty((0,), dtype=int),
                        gtb[:, :5] if len(gtb) > 0 else np.empty((0, 5)),
                        gtc.flatten() if len(gtc) > 0 else np.empty((0,)),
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

    # Compute metrics
    summary = metrics.get_summary()

    # Subset definitions
    coco_ids = list(range(80))
    dota_ids = list(range(80, 95))
    cube_ids = list(range(95, 161))

    # Reporting
    print()
    print("=" * 70)
    arch_label = {"moe": "MoE", "unified": "Single-Head", "fused": "Fused"}.get(args.arch, args.arch)
    print(f"  {arch_label} OBB YOLO26 — Evaluation Results")
    print("=" * 70)
    print()
    print(f"  Checkpoint:     {args.checkpoint}")
    print(f"  Epoch:          {ckpt_epoch}")
    print(f"  Architecture:   {args.arch}")
    print(f"  Validation set: {n_images} images ({num_batches} batches)")
    print(f"  Time:           {elapsed:.1f}s")
    print()

    avg_loss = total_loss / max(num_batches, 1)
    print(f"  Loss:           {avg_loss:.4f}")
    print()

    print(f"  Detections:     {n_det} total ({n_det/max(n_images,1):.2f}/img)")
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

    ap50_coco, _ = print_subset("COCO (0-79)", coco_ids, summary, metrics.num_gt)
    ap50_dota, _ = print_subset("DOTA (80-94)", dota_ids, summary, metrics.num_gt)
    ap50_normal_all, _ = print_subset("Normal (0-94)", list(range(95)), summary, metrics.num_gt)
    if args.cube_dir:
        ap50_cube, _ = print_subset("Cubes (95-160)", cube_ids, summary, metrics.num_gt)
    else:
        print(f"  {'Cubes (95-160)':<20}  {'N/A':<8}  {'N/A':<8}  {'N/A':<8}")
    ap50_all, _ = print_subset("All (0-160)", list(range(161)), summary, metrics.num_gt)
    print()

    # Top classes
    print("  Top-10 classes by AP50:")
    sorted_classes = sorted(
        [(c, v.get("AP50", 0.0), v.get("num_gt", 0))
         for c, v in summary.items()],
        key=lambda x: -x[1],
    )[:10]
    for c, ap50, ngt in sorted_classes:
        if c < 80:
            name = COCO_CLASSES[c] if c < len(COCO_CLASSES) else f"coco_{c}"
        elif c < 95:
            name = DOTA_CLASSES[c - DOTA_OFFSET] if c - DOTA_OFFSET < len(DOTA_CLASSES) else f"dota_{c}"
        else:
            name = CUBE_CLASS_NAMES[c - 95] if c - 95 < len(CUBE_CLASS_NAMES) else f"cube_{c}"
        print(f"    {c:3d} {name:<20} AP50={ap50:.4f}  GT={ngt}")
    print()

    print("=" * 70)


if __name__ == "__main__":
    main()
