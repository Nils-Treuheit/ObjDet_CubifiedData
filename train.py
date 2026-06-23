#!/usr/bin/env python3
"""Train a YOLO26 model on a custom detection dataset with optional on-the-fly cube augmentation."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLO26 on custom dataset"
    )
    parser.add_argument("--data", type=str, required=True, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo26m",
                        choices=["yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"],
                        help="Model size (default: yolo26m)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--device", type=str, default="0",
                        help="Device (e.g., '0' for GPU 0, 'cpu', '0,1' for multi-GPU)")
    parser.add_argument("--workers", type=int, default=8, help="Data loading workers")
    parser.add_argument("--lr", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--momentum", type=float, default=0.937, help="The momentum of the optimizer")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--project", type=str, default=None,
                        help="Output directory (default: runs/)")
    parser.add_argument("--name", type=str, default=None, help="Experiment name")
    parser.add_argument("--pretrained", action="store_true", default=True,
                        help="Start from pretrained weights")
    parser.add_argument("--freeze", type=int, default=0,
                        help="Freeze first N backbone layers (0 = no freeze)")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (0 = disable)")
    parser.add_argument("--cube-dir", type=str, default=None,
                        help="Path to cube dataset for on-the-fly augmentation")
    parser.add_argument("--class-offset", type=int, default=80,
                        help="Class ID offset for cube classes (default: 80 for COCO)")
    parser.add_argument("--debug-pipeline", action="store_true",
                        help="Run pipeline debug on one image and exit")
    parser.add_argument("--debug-index", type=int, default=0,
                        help="Starting batch index for debug pipeline")
    parser.add_argument("--debug-count", type=int, default=1,
                        help="Number of batches to process (from --debug-index)")
    parser.add_argument("--debug-output", type=str, default="debug_info",
                        help="Output directory for debug pipeline")
    args = parser.parse_args()

    models_dir = Path(__file__).parent / "models"

    if args.pretrained:
        weight_path = models_dir / f"{args.model}.pt"
        if not weight_path.exists():
            weight_path = args.model
    else:
        weight_path = None

    print(f"Using weights: {weight_path or 'from scratch'}")
    print(f"Data config:   {args.data}")
    print(f"Device:        {args.device}")
    print(f"Batch size:    {args.batch}")
    print(f"Image size:    {args.imgsz}")
    print(f"Epochs:        {args.epochs}")
    if args.cube_dir:
        print(f"Cube dataset:  {args.cube_dir}")
        print(f"Class offset:  {args.class_offset}")
    print()

    # ------------------------------
    # Debug pipeline mode
    # ------------------------------
    if args.debug_pipeline:
        import copy
        import yaml
        import tempfile
        import cv2
        import numpy as np
        from ultralytics.data.build import build_yolo_dataset
        from ultralytics.cfg import DEFAULT_CFG_DICT
        from ultralytics.utils import IterableSimpleNamespace
        from datasets.debug_pipeline import (
            run_pipeline_debug,
            load_coco_labels_for_image,
        )

        print("\n=== DEBUG PIPELINE MODE ===")

        data_dict = yaml.safe_load(open(args.data))
        base = Path(data_dict.get("path", "."))
        train_rel = data_dict["train"]
        train_path = (base / train_rel).resolve()
        names = data_dict.get("names", {})

        ann_file = base / "annotations" / f"instances_{train_rel}.json"

        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        all_ims = sorted(
            p for p in Path(train_path).iterdir()
            if p.suffix.lower() in img_exts
        )
        if not all_ims:
            raise FileNotFoundError(f"No images found in {train_path}")
        if args.debug_index >= len(all_ims):
            raise IndexError(
                f"debug-index {args.debug_index} out of range "
                f"(only {len(all_ims)} images in {train_path})"
            )

        # Debug hyp: real training values for all transforms
        hyp = IterableSimpleNamespace(**{
            **DEFAULT_CFG_DICT,
            "imgsz": args.imgsz,
            "rect": False,
            "cache": False,
            "single_cls": False,
            "task": "detect",
            "classes": None,
            "fraction": 1.0,
        })

        batch_size = args.batch
        batch_start = args.debug_index
        num_batches = args.debug_count

        for batch_idx in range(batch_start, batch_start + num_batches):
            out_dir = Path(args.debug_output)
            out_dir.mkdir(parents=True, exist_ok=True)

            img_start = batch_idx * batch_size
            img_end = min(img_start + batch_size, len(all_ims))
            batch_ims = all_ims[img_start:img_end]

            if len(batch_ims) < batch_size:
                print(f"\n  WARNING: only {len(batch_ims)}/{batch_size} images available for batch {batch_idx}")
            else:
                print(f"\n--- Batch {batch_idx}: {len(batch_ims)} images ---")

            # Build a batch dataset with all images in this batch
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                for im in batch_ims:
                    f.write(str(im) + "\n")
                tmp_list = f.name

            batch_ds = build_yolo_dataset(
                hyp, tmp_list, batch=batch_size, data=data_dict,
                mode="train", rect=False, stride=32,
            )

            # Inject COCO labels for every image in the batch
            from ultralytics.utils.instance import Instances

            for img_idx, im_file in enumerate(batch_ims):
                raw_labels_np = load_coco_labels_for_image(str(ann_file), im_file.name)
                if len(raw_labels_np) > 0:
                    coco_cls = raw_labels_np[:, 0].astype(np.float32)
                    coco_bboxes = raw_labels_np[:, 1:5].astype(np.float32)
                    batch_ds.labels[img_idx]["cls"] = coco_cls
                    batch_ds.labels[img_idx]["bboxes"] = coco_bboxes
                    batch_ds.labels[img_idx]["instances"] = Instances(
                        bboxes=coco_bboxes,
                        bbox_format="xywh",
                        normalized=True,
                    )

            if args.cube_dir:
                from datasets.cube_augmenter import OnTheFlyCubeAugmentation
                from datasets.cube_dataset import wrap_dataset_with_cubes
                cube_aug = OnTheFlyCubeAugmentation(
                    dice_root_dir=args.cube_dir,
                    class_offset=args.class_offset,
                )
                batch_ds = wrap_dataset_with_cubes(batch_ds, cube_aug)

            # Process each image in the batch through the full transform pipeline
            from ultralytics.data.augment import Compose

            def _flatten(tr):
                if isinstance(tr, Compose):
                    for sub in tr.tolist():
                        yield from _flatten(sub)
                else:
                    yield tr

            transforms_list = list(_flatten(batch_ds.transforms))

            for img_idx, im_file in enumerate(batch_ims):
                batch_label = f"batch{batch_idx}_img{img_idx}"

                # Stage 0: original image (native resolution, COCO labels only)
                raw_img = cv2.imread(str(im_file))
                raw_labels_np = load_coco_labels_for_image(str(ann_file), im_file.name)

                # Stage 1: after load_image + cube placement (before YOLO transforms)
                pre = batch_ds.get_image_and_label(img_idx)
                print(f"  {batch_label}: {im_file.name} ({len(pre['cls'])} objects after cubification)")

                # Stage 2: apply transforms step by step
                intermediate = []
                data = copy.deepcopy(pre)
                for t in transforms_list:
                    name = type(t).__name__
                    try:
                        data = t(data)
                    except Exception as e:
                        print(f"    [SKIP] {name}: {e}")
                        break
                    if data is None:
                        break
                    intermediate.append((name, copy.deepcopy(data)))

                run_pipeline_debug(
                    im_file=im_file,
                    output_dir=out_dir,
                    raw_img=raw_img,
                    raw_labels=raw_labels_np,
                    class_names=names,
                    pre_transform=pre,
                    intermediate=intermediate,
                    batch_label=batch_label,
                )

            Path(tmp_list).unlink()

        print(f"\nDone. Output in {args.debug_output}/")
        return

    # ------------------------------
    # Normal training mode
    # ------------------------------

    # Pre-build COCO cache files so the YOLO dataset finds labels immediately
    import yaml
    from datasets.coco_loader import build_coco_cache

    data_cfg = yaml.safe_load(open(args.data))
    data_root = Path(data_cfg.get("path", "."))
    for split in ("train", "val"):
        img_dir = data_root / data_cfg[split]
        ann_path = data_root / "annotations" / f"instances_{data_cfg[split]}.json"
        cache_path = img_dir.with_suffix(".cache")
        if ann_path.exists():
            build_coco_cache(str(cache_path), str(img_dir), str(ann_path),
                             prefix=f"{split}: ")

    model = YOLO(weight_path) if weight_path else YOLO(args.model + ".yaml")

    # Patch trainer to inject COCO JSON labels and optionally add cube augmentation
    from datasets.coco_loader import inject_coco_labels, rewrite_cache, get_annotation_path_from_imgdir
    from datasets.cube_dataset import wrap_dataset_with_cubes

    orig_build_dataset = DetectionTrainer.build_dataset

    cube_aug = None
    if args.cube_dir:
        from datasets.cube_augmenter import OnTheFlyCubeAugmentation

        cube_aug = OnTheFlyCubeAugmentation(
            dice_root_dir=args.cube_dir,
            class_offset=args.class_offset,
        )

    def patched_build_dataset(self, img_path, mode="train", batch=None):
        ds = orig_build_dataset(self, img_path, mode, batch)
        ann_path = get_annotation_path_from_imgdir(img_path)
        if Path(ann_path).exists():
            inject_coco_labels(ds, ann_path)
            rewrite_cache(ds)
        if cube_aug is not None:
            ds = wrap_dataset_with_cubes(ds, cube_aug)
        return ds

    DetectionTrainer.build_dataset = patched_build_dataset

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
        )
    finally:
        DetectionTrainer.build_dataset = orig_build_dataset

    print(f"\nTraining complete. Best model saved in {results.save_dir}")


if __name__ == "__main__":
    main()
