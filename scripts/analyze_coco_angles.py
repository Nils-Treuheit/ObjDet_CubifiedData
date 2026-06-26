#!/usr/bin/env python3
"""Analyze COCO object angles: compare minAreaRect (from seg masks) vs hbb2obb (SAM)."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. Load COCO JSON
# ---------------------------------------------------------------------------

COCO_ANN = "/mnt/HDD1/Project_Data/public_datasets/coco/annotations/instances_train2017.json"
COCO_IMG = "/mnt/HDD1/Project_Data/public_datasets/coco/train2017"


def load_coco():
    print(f"Loading COCO JSON ({COCO_ANN})...")
    with open(COCO_ANN) as f:
        return json.load(f)


COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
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


# ---------------------------------------------------------------------------
# 2. minAreaRect from segmentation mask
# ---------------------------------------------------------------------------

def obb_from_polygon(segmentation, img_w, img_h):
    """Compute OBB from COCO polygon using minAreaRect.
    
    Returns: (cx, cy, w, h, angle_deg) in normalized coords, angle in degrees [-90, 0).
    """
    pts = np.array(segmentation, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), angle_deg = rect
    return (cx / img_w, cy / img_h, w / img_w, h / img_h, angle_deg)


def obb_from_polygon_corners(segmentation, img_w, img_h):
    """Get 4 corners of OBB from polygon.
    
    Returns: (4, 2) normalized corner coordinates.
    """
    pts = np.array(segmentation, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    box[:, 0] /= img_w
    box[:, 1] /= img_h
    return box


def is_valid_polygon(seg):
    """Check if segmentation field is a polygon (not RLE)."""
    if isinstance(seg, list) and len(seg) > 0:
        if isinstance(seg[0], list):
            return True, seg[0]  # Take first polygon
        if isinstance(seg[0], (int, float)):
            return True, seg
    return False, None


# ---------------------------------------------------------------------------
# 3. Analysis: segmentation-based angles
# ---------------------------------------------------------------------------

def analyze_segmentation_angles(coco, max_images=None):
    """Compute OBB angles from COCO segmentation masks for all (or N) images."""
    name_to_id = {}
    id_to_img = {}
    for img in coco["images"]:
        name_to_id[img["file_name"]] = img["id"]
        id_to_img[img["id"]] = img

    sorted_cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_map = {cat["id"]: i for i, cat in enumerate(sorted_cats)}

    img_to_anns = defaultdict(list)
    for ann in coco["annotations"]:
        img_to_anns[ann["image_id"]].append(ann)

    # Per-class angle storage
    class_angles = defaultdict(list)
    total_objects = 0
    processed = 0
    skipped_no_seg = 0
    skipped_bad_poly = 0

    img_ids = list(id_to_img.keys())
    if max_images:
        random.shuffle(img_ids)
        img_ids = img_ids[:max_images]

    for img_id in img_ids:
        img_info = id_to_img[img_id]
        anns = img_to_anns.get(img_id, [])
        for ann in anns:
            total_objects += 1
            seg = ann.get("segmentation")
            if not seg:
                skipped_no_seg += 1
                continue
            valid, polygon = is_valid_polygon(seg)
            if not valid:
                skipped_bad_poly += 1
                continue

            result = obb_from_polygon(polygon, img_info["width"], img_info["height"])
            if result is None:
                skipped_bad_poly += 1
                continue

            cx, cy, w, h, angle_deg = result
            cls_id = cat_map.get(ann["category_id"], -1)
            if cls_id >= 0:
                class_angles[cls_id].append(angle_deg)
                processed += 1

    return class_angles, processed, total_objects, skipped_no_seg, skipped_bad_poly


# ---------------------------------------------------------------------------
# 4. Results
# ---------------------------------------------------------------------------

def print_angle_stats(class_angles, processed, total, skipped_no_seg, skipped_bad):
    """Print per-class and overall angle statistics."""
    print(f"\n{'=' * 70}")
    print(f"COCO Angle Analysis from Segmentation Masks")
    print(f"{'=' * 70}")
    print(f"Total objects in COCO JSON: {total}")
    print(f"Processed (had valid polygon): {processed}")
    print(f"Skipped (no segmentation): {skipped_no_seg}")
    print(f"Skipped (bad polygon): {skipped_bad}")
    print(f"{'=' * 70}\n")

    all_angles = []
    n_total = 0

    print(f"{'Class':<30} {'Objects':>10} {'Mean |θ|':>10} {'Std':>10} {'Min':>8} {'Max':>8}")
    print("-" * 80)

    for cls_id in sorted(class_angles.keys()):
        angles = class_angles[cls_id]
        abs_angles = np.abs(angles)
        name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else f"cls_{cls_id}"
        n = len(angles)
        n_total += n
        if n > 0:
            mean_abs = np.mean(abs_angles)
            std = np.std(abs_angles)
            min_a = np.min(angles)
            max_a = np.max(angles)
            print(f"{name:<30} {n:>10} {mean_abs:>10.3f} {std:>10.3f} {min_a:>8.1f} {max_a:>8.1f}")
        all_angles.extend(abs_angles)

    print("-" * 80)
    all_arr = np.array(all_angles)
    print(f"{'TOTAL':<30} {n_total:>10} {np.mean(all_arr):>10.3f} {np.std(all_arr):>10.3f} "
          f"{np.min(all_arr):>8.1f} {np.max(all_arr):>8.1f}")
    print()

    # Distribution summary
    percentiles = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    print(f"Overall |angle| distribution (degrees):")
    for p in percentiles:
        print(f"  P{p:>3d}: {np.percentile(all_arr, p):.2f}")

    return all_arr


# ---------------------------------------------------------------------------
# 5. hbb2obb comparison (subset)
# ---------------------------------------------------------------------------

def analyze_hbb2obb_angles(coco, num_images=100):
    """Run hbb2obb on a subset and return per-class angles."""
    from hbb2obb.converter import hbb2obb

    name_to_id = {}
    id_to_img = {}
    for img in coco["images"]:
        name_to_id[img["file_name"]] = img["id"]
        id_to_img[img["id"]] = img

    sorted_cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_map = {cat["id"]: i for i, cat in enumerate(sorted_cats)}

    img_to_anns = defaultdict(list)
    for ann in coco["annotations"]:
        img_to_anns[ann["image_id"]].append(ann)

    # Select images
    img_ids = list(id_to_img.keys())
    random.shuffle(img_ids)
    img_ids = img_ids[:num_images]

    class_angles_sam = defaultdict(list)
    processed = 0
    skipped = 0

    tmp_dir = Path("/mnt/HDD1/tmp/hbb2obb_coco")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    hbb_dir = tmp_dir / "labels"
    hbb_dir.mkdir(exist_ok=True)

    for img_id in img_ids:
        img_info = id_to_img[img_id]
        img_path = Path(COCO_IMG) / img_info["file_name"]
        if not img_path.exists():
            skipped += 1
            continue

        anns = img_to_anns.get(img_id, [])
        if not anns:
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]

        # Write YOLO format labels
        label_lines = []
        for ann in anns:
            cls_id = cat_map.get(ann["category_id"], -1)
            if cls_id < 0:
                continue
            x, y, bw, bh = ann["bbox"]
            cx, cy = x + bw / 2, y + bh / 2
            label_lines.append(f"{cls_id} {cx/w:.6f} {cy/h:.6f} {bw/w:.6f} {bh/h:.6f}")

        label_file = hbb_dir / f"{img_path.stem}.txt"
        label_file.write_text("\n".join(label_lines))

        # Run hbb2obb
        try:
            obb_result = hbb2obb(
                img_path=img_path,
                hbb_dir=hbb_dir,
                sam_models="sam_b.pt",
                imgsz=1280,
                scale_factors=0.05,
                opening_kernel_percentage=0.15,
            )

            if obb_result is not None and len(obb_result) > 0:
                for row in obb_result:
                    cls_id = int(row[0])
                    # row is [cls, x1, y1, x2, y2, x3, y3, x4, y4]
                    corners = row[1:].reshape(4, 2)
                    rect = cv2.minAreaRect(corners.astype(np.float32))
                    angle_deg = rect[2]
                    class_angles_sam[cls_id].append(angle_deg)
                    processed += 1
        except Exception as e:
            print(f"  Error on {img_path.name}: {e}")
            skipped += 1

        if (len(class_angles_sam) % 20) == 0 and processed > 0:
            print(f"  Processed {processed} objects from {len(class_angles_sam)} images...")

        # Clean up label file
        label_file.unlink(missing_ok=True)

    return class_angles_sam, processed, skipped


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compare_angles(seg_angles, sam_angles, cls_id, name):
    """Compare angle distributions for a specific class between two methods."""
    if cls_id not in seg_angles or cls_id not in sam_angles:
        return None
    se = np.abs(np.array(seg_angles[cls_id]))
    sa = np.abs(np.array(sam_angles[cls_id]))
    if len(sa) < 3:
        return None
    return {
        "class": name,
        "n_seg": len(se),
        "n_sam": len(sa),
        "seg_mean": np.mean(se),
        "sam_mean": np.mean(sa),
        "seg_std": np.std(se),
        "sam_std": np.std(sa),
        "diff_mean": np.mean(se) - np.mean(sa),
        "ks_stat": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=None, help="Max images for seg analysis")
    parser.add_argument("--hbb2obb-images", type=int, default=0, help="N images for hbb2obb (0 = skip)")
    args = parser.parse_args()

    coco = load_coco()

    # --- Part 1: Segmentation-based OBB ---
    print("\n[1/2] Computing OBB from COCO segmentation masks...")
    seg_angles, processed, total, skipped_no_seg, skipped_bad = analyze_segmentation_angles(
        coco, max_images=args.max_images
    )
    all_arr = print_angle_stats(seg_angles, processed, total, skipped_no_seg, skipped_bad)

    # Save segmentation-based angles
    seg_out = Path("scripts/coco_angles_seg.npz")
    np.savez_compressed(seg_out, **{str(k): np.array(v) for k, v in seg_angles.items()})
    print(f"Saved segmentation angles to {seg_out}")

    # --- Part 2: hbb2obb comparison (optional) ---
    if args.hbb2obb_images > 0:
        print(f"\n[2/2] Running hbb2obb on {args.hbb2obb_images} images...")
        sam_angles, sam_processed, sam_skipped = analyze_hbb2obb_angles(coco, args.hbb2obb_images)
        print(f"\nhbb2obb results: {sam_processed} objects, {sam_skipped} skipped")

        print(f"\n{'=' * 70}")
        print(f"Comparison: Segmentation vs hbb2obb (SAM)")
        print(f"{'=' * 70}")

        comparisons = []
        # Compute max common class IDs
        common_classes = set(seg_angles.keys()) & set(sam_angles.keys())
        for cls_id in sorted(common_classes):
            name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else f"cls_{cls_id}"
            comp = compare_angles(seg_angles, sam_angles, cls_id, name)
            if comp:
                comparisons.append(comp)

        # Print comparison table
        print(f"\n{'Class':<25} {'N_seg':>8} {'N_sam':>8} {'|θ|_seg':>8} {'|θ|_sam':>8} {'diff':>8}")
        print("-" * 65)
        total_diff = 0
        count_with_diff = 0
        for c in comparisons:
            print(f"{c['class']:<25} {c['n_seg']:>8} {c['n_sam']:>8} "
                  f"{c['seg_mean']:>8.3f} {c['sam_mean']:>8.3f} {c['diff_mean']:>8.3f}")
            total_diff += c['diff_mean']
            count_with_diff += 1

        if count_with_diff > 0:
            avg_diff = total_diff / count_with_diff
            print("-" * 65)
            print(f"{'AVG DIFF':<25} {'':>16} {avg_diff:>8.3f} {'(seg - sam)':>10}")


if __name__ == "__main__":
    main()
