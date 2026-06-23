# YOLO26 Retrain with On-the-Fly Cube Augmentation

## Overview

This pipeline trains YOLO detection models on COCO with an optional on-the-fly cube/character augmentation. During training, character images (digits 0-9, letters A-Z in black/white variants) are composited onto COCO images with realistic occlusion handling, teaching the model to detect both COCO objects and these characters simultaneously.

## Architecture

```
train.py                          — Entry point (modified to support --cube-dir)
data/coco_cubes.yaml              — 146-class config (80 COCO + 66 cube classes)
datasets/
├── cube_augmenter.py             — OnTheFlyCubeAugmentation (adapted from cubify_yolo.py)
├── cube_dataset.py               — wrap_dataset_with_cubes() for Ultralytics YOLO integration
└── debug_pipeline.py             — Pipeline debug visualisation
```

## Usage

### Standard training (COCO only)
```bash
python train.py --data data/coco.yaml --model yolo26m --epochs 100
```

### Training with cube augmentation
```bash
python train.py --data data/coco_cubes.yaml --model yolo26m --epochs 100 \
  --cube-dir /mnt/HDD1/Project_Data/classes_full/classes --class-offset 80
```

### Debug pipeline (visualise one image through all processing stages)
```bash
python train.py --data data/coco_cubes.yaml --cube-dir /mnt/HDD1/Project_Data/classes_full/classes \
  --debug-pipeline --debug-index 0 --debug-output debug_info
```

## How the cube augmentation works

1. **Loading**: For each COCO image, the augmenter randomly decides (probabiliy `p`) whether to add cubes
2. **Background removal**: Cube images in `_B` (black background) and `_W` (white background) folders get proper alpha masks via Otsu thresholding so only the character is composited
3. **Placement**: 1-5 cubes are placed per image with:
   - Random rotation (0-360°)
   - Random scale (5-25% of image width)
   - Occlusion protection: each cube covers <25% of any existing object, and cubes overlap each other <25% individually / <50% total
4. **Output**: New labels are added in standard YOLO format (`class_id, xc, yc, w, h` normalized), using the axis-aligned bounding box of the visible cube pixels

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `p` | 0.5 | Probability that augmentation triggers per image |
| `min_scale` | 0.05 | Minimum cube size relative to image width |
| `max_scale` | 0.25 | Maximum cube size relative to image width |
| `min_cubes` | 1 | Min cubes per image (when triggered) |
| `max_cubes` | 5 | Max cubes per image |
| `max_attempts` | 5 | Placement attempts per cube before giving up |
| `class_offset` | 80 | First class ID for cube classes (COCO = 0-79, cubes = 80-145) |

These can be adjusted by editing `OnTheFlyCubeAugmentation.__init__` in `datasets/cube_augmenter.py`.

## Debug pipeline output

Running with `--debug-pipeline` creates a `debug_info/` directory containing:

| File | Description |
|------|-------------|
| `00_original.jpg` | Raw COCO image from disk |
| `00_original_labeled.jpg` | Original image with ground-truth boxes drawn |
| `01_cubes.jpg` | Image after cube compositing |
| `01_cubes_labeled.jpg` | With all boxes (COCO + cubes) drawn |
| `02_transformed.jpg` | Final training image (after mosaic, flip, HSV, etc.) |
| `02_transformed_labeled.jpg` | With final label boxes drawn |
| `pipeline_info.json` | Full metadata: class IDs, bbox counts, config |

## Cube dataset layout

```
/mnt/HDD1/Project_Data/classes_full/classes/
├── 0_B/      — Digit "0", black background, 136 images
├── 0_W/      — Digit "0", white background, 136 images
├── 1_B/
├── 1_W/
├── ...
├── 9_W/
├── A_B/      — Letter "A", black background
├── A_W/      — Letter "A", white background
├── ...
└── Z_W/
```
66 folders total: 10 digits + 26 letters × 2 colour variants (some digit variants missing).

## Class ID mapping

- COCO classes (0-79): standard COCO 80-class set
- Cube classes (80-145): sorted alphabetically by folder name
  - 80 = `0_B`, 81 = `0_W`, 82 = `1_B`, 83 = `1_W`, ...
  - 94 = `A_B`, 95 = `A_W`, ...

Adjust with `--class-offset` if your base dataset has fewer/more than 80 classes.
