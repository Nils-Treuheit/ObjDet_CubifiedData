#!/usr/bin/env python3
"""Validate a trained YOLO26 model on a test/val dataset (detect or obb)."""

import argparse
from pathlib import Path

import yaml
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.models.yolo.obb.val import OBBValidator

from datasets.cube_augmenter import OnTheFlyCubeAugmentation
from datasets.cube_dataset import wrap_dataset_with_cubes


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
        from datasets.coco_loader import inject_coco_labels
        inject_coco_labels(dataset, ann_path, use_obb=use_obb)
    elif fmt == "dota":
        from datasets.dota_loader import inject_dota_labels
        inject_dota_labels(dataset, ann_path)
    from datasets.coco_loader import rewrite_cache
    rewrite_cache(dataset)


def load_data_config(data_path):
    with open(data_path) as f:
        return yaml.safe_load(f)


def compute_subset_map(ap, ap_class_index, class_ids):
    mask = np.isin(ap_class_index, class_ids)
    if not mask.any():
        return None
    subset_ap = ap[mask]
    map_95 = subset_ap.mean()
    map_50 = subset_ap[:, 0].mean()
    map_75 = subset_ap[:, 5].mean()
    return map_95, map_50, map_75


def main():
    parser = argparse.ArgumentParser(description="YOLO26 validation")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained .pt model")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to data.yaml")
    parser.add_argument("--task", type=str, default="detect",
                        choices=["detect", "obb"],
                        help="Task type (detect=HBB, obb=oriented bbox)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="Device")
    parser.add_argument("--conf", type=float, default=0.001,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6,
                        help="NMS IoU threshold for evaluation")
    parser.add_argument("--project", type=str, default=None,
                        help="Output directory (default: runs/)")
    parser.add_argument("--name", type=str, default=None,
                        help="Output subdirectory")
    parser.add_argument("--half", action="store_true",
                        help="Use FP16")
    parser.add_argument("--save-json", action="store_true",
                        help="Save COCO JSON results")
    parser.add_argument("--plots", action="store_true", default=True,
                        help="Generate plots")
    parser.add_argument("--cube-dir", type=str, default=None,
                        help="Path to cube dataset for on-the-fly augmentation")
    parser.add_argument("--class-offset", type=int, default=80,
                        help="Class ID offset for cube classes (default: 80 for COCO)")
    args = parser.parse_args()

    use_obb = args.task == "obb"

    print(f"Model: {args.model}")
    print(f"Data:  {args.data}")
    print(f"Task:  {args.task}")
    print(f"Device: {args.device}")
    print()

    cfg = load_data_config(args.data)
    names = cfg["names"]
    nc = cfg["nc"]

    original_ids = [i for i in range(nc) if "_" not in str(names[i])]
    cube_ids = [i for i in range(nc) if "_" in str(names[i])]

    print(f"Original classes ({len(original_ids)}): {names[original_ids[0]]} .. {names[original_ids[-1]]}")
    if cube_ids:
        print(f"Cube classes ({len(cube_ids)}): {names[cube_ids[0]]} .. {names[cube_ids[-1]]}")
    print()

    # Pre-build cache
    data_root = Path(cfg.get("path", "."))
    img_dir = data_root / cfg["val"]
    ann_path, ann_fmt = _get_annotation_path(str(img_dir))
    cache_path = img_dir.with_suffix(".cache")
    if ann_fmt == "coco":
        from datasets.coco_loader import build_coco_cache
        if Path(ann_path).exists():
            build_coco_cache(str(cache_path), str(img_dir), str(ann_path),
                             prefix="val: ", use_obb=use_obb)
    elif ann_fmt == "dota":
        from datasets.dota_loader import build_dota_cache
        if ann_path:
            build_dota_cache(str(cache_path), str(img_dir), str(ann_path),
                             prefix="val: ")

    # Patch validator to inject labels and optionally add cube augmentation
    model = YOLO(args.model)

    if use_obb:
        ValidatorClass = OBBValidator
    else:
        ValidatorClass = DetectionValidator

    cube_aug = None
    if args.cube_dir:
        cube_aug = OnTheFlyCubeAugmentation(
            dice_root_dir=args.cube_dir,
            class_offset=args.class_offset,
            obb_mode=use_obb,
        )

    orig_build_dataset = ValidatorClass.build_dataset

    def patched_build_dataset(self, img_path, mode="val", batch=None):
        ds = orig_build_dataset(self, img_path, mode, batch)
        ann_path, ann_fmt = _get_annotation_path(img_path)
        if ann_fmt:
            _inject_labels(ds, ann_path, ann_fmt, use_obb=use_obb)
        if cube_aug is not None:
            ds = wrap_dataset_with_cubes(ds, cube_aug)
        return ds

    ValidatorClass.build_dataset = patched_build_dataset

    try:
        metrics = model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            project=args.project,
            name=args.name,
            half=args.half,
            save_json=args.save_json,
            plots=args.plots,
            task=args.task,
        )
    finally:
        ValidatorClass.build_dataset = orig_build_dataset

    if use_obb:
        ap = metrics.obb.ap
        ap_class_index = metrics.obb.ap_class_index
    else:
        ap = metrics.box.ap
        ap_class_index = metrics.box.ap_class_index

    print(f"\n{'':>20}  mAP50-95  mAP50    mAP75")
    print("-" * 50)

    for label, class_ids in [("All", list(range(nc))),
                              ("Original", original_ids),
                              ("Cubes", cube_ids)]:
        result = compute_subset_map(ap, ap_class_index, class_ids)
        if result is None:
            print(f"{label:>20}  no predictions")
        else:
            m, m50, m75 = result
            print(f"{label:>20}  {m:.4f}    {m50:.4f}  {m75:.4f}")


if __name__ == "__main__":
    main()
