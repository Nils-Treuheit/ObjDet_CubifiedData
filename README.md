# YOLO26 OBB – Standard / Unified / MoE Training & Evaluation

## Overview

Three training modes via `--arch` flag. All start from COCO-pretrained YOLO26 weights and adapt them for oriented bounding box (OBB) detection, optionally with on-the-fly cube (character) augmentation.

| `--arch` | Description | Classes | Head | Reuses Weights |
|----------|-------------|---------|------|----------------|
| `standard` | Ultralytics YOLO (`DetectionTrainer`/`OBBTrainer`) | Dataset-defined | Original YOLO head | Full model + head |
| `unified` | Single OBB26 head, fused COCO+DOTA+cubes | 161 (0–160) | One `OBB26` head | Backbone only; head replaced |
| `moe` | Dual OBB26 heads + learned gate | 95 normal + 66 cube | Two `OBB26` heads + gate convs | Backbone only; heads + gate built from scratch |

## Strategy & Design Choices

### Why three modes?

| Mode | Use case |
|------|----------|
| `standard` | Baseline / ablation: unmodified ultralytics training loop, single dataset, optional cube aug. Useful for comparing against our custom pipeline on equal footing. |
| `unified` | Primary mode: one model that handles COCO (0–79), DOTA (80–94), and cubes (95–160) jointly. Simpler than MoE, stronger when the model has enough capacity and the cube task benefits from sharing features with regular objects. |
| `moe` | Expert decomposition: normal objects and cube characters may benefit from **head-specific features** (different spatial scales, rotation statistics). The gate learns to route each object to the better head. More parameters, more flexible. |

### Why start from COCO-pretrained weights?

The COCO-pretrained YOLO26 backbone already knows general visual features (edges, textures, shapes). All three modes discard the original head and attach task-specific heads, but keep the backbone. This dramatically reduces training time compared to training from scratch.

- **`--arch standard`**: keeps the original head (OBB variant from `yolo26m-obb.pt` or detect from `yolo26m.pt`).
- **`--arch unified|moe`**: discard the loaded head and attach fresh `OBB26` heads (unified: single 161-cls; moe: two 95/66-cls heads + gate convs). The backbone, neck, and any shared convs are reused via `load_state_dict`.

### Weights flow (pretrained → head adaptation)

```
models/yolo26m.pt  (COCO detect, 80 cls)
  │
  ├── --arch standard --task detect
  │     └── use as-is (head kept)
  │
  ├── --arch standard --task obb
  │     └── need yolo26m-obb.pt (or head auto-replaced by OBBTrainer)
  │
  ├── --arch unified
  │     ├── backbone + neck copied from yolo26m.pt
  │     ├── head: new OBB26(nc=161) ← partial weights from loaded head (cv2/cv3/cv4 where shapes match)
  │     └── stride, anchors etc. cloned from loaded model
  │
  └── --arch moe
        ├── backbone + neck copied from yolo26m.pt
        ├── heads: two new OBB26(nc_normal=95, nc_cube=66) ← partial weights from loaded head
        ├── gate: fresh convs (random init), no pretrained weights
        └── stride cloned from loaded model
```

### Why custom dataset (MoEDataset) instead of ultralytics' built-in?

The fused COCO+DOTA+cubes pipeline needs:
1. **Joint image list**: interleaving COCO and DOTA images, each with its own annotation format (JSON vs txt).
2. **On-the-fly cubification**: compositing character images onto detection images before mosaic/mixup/perspective, so all geometric transforms apply to both real objects and composited characters identically.
3. **Scheduled augmentation strength**: mosaic, mixup, HSV, and perspective all ramp from zero to full over the augmentation window.

Ultralytics' built-in dataset doesn't support interleaved multi-source data or per-epoch augmentation scheduling.

### Why three parallel training loops in train.py?

Each architecture returns different outputs from forward and consumes different targets:
- **Standard**: delegates to ultralytics' own train loop.
- **Unified**: `model(imgs)` → single pred dict → one `E2ELoss` call.
- **MoE**: `model(imgs)` → dict with `"normal"`, `"cube"`, `"gate_logit"` → separate losses for each head + gate.

A unified `forward` that handles both would be tangled with conditionals; three explicit branches are clearer.

### Why focal gamma annealing?

The focal loss gamma controls how much easy examples are down-weighted. Early in training, high gamma (3.0) helps the model focus on hard objects; later, lower gamma (1.0 → standard cross-entropy) lets the model refine all predictions equally. Cosine annealing provides a smooth transition.

### Why weight decay annealing?

Weight decay is a regulariser. Early in training, higher decay helps prevent overfitting to the (initially small) effective dataset under strong augmentation. Later, decaying it to zero lets the model fit finer details. Cosine shape matches the LR schedule for consistency.

### Why cube probability ramp 0.33→0.75, not fixed?

Starting with low cube probability in early epochs lets the model learn basic COCO/DOTA OBB before being exposed to composited characters. Ramping to 0.75 ensures cube characters are seen frequently enough by late training.

## Files

| File | Purpose |
|------|---------|
| `train.py` | Training script (all three archs) |
| `eval.py` | Evaluation script (all three archs) |
| `models/moe_model.py` | `SingleHeadOBB`, `MoEYOLO`, `LossModel` |
| `models/losses.py` | `BalancedFocalOBBLoss`, `compute_instance_weights` |
| `datasets/cube_augmenter.py` | On-the-fly cube compositing |
| `aug_data_pipeline_check.py` | 4-panel pipeline visualiser |

## Training

### Standard (ultralytics YOLO)

```bash
python train.py --arch standard --data data/coco.yaml \
  --model yolo26m-obb --task obb --epochs 100 --batch 16 \
  --lr 0.01 --name standard_obb
```

### Unified (single head, 161 cls) — recommended

```bash
python train.py --arch unified --weights models/yolo26m.pt \
  --batch 12 --epochs 200 --name unified_optimized \
  --lr 0.01 --wd-start 0.0005 --wd-end 0.0 \
  --gamma-start 3.0 --gamma-end 1.0 \
  --aug-start-epoch 5 --aug-end-epoch 160 \
  --label-smoothing 0.1 --warmup-epochs 5 --grad-clip 1.0 \
  --cube-dir /mnt/HDD1/Project_Data/classes_full/classes --cube-p 0.5 \
  --val-interval 5 --accumulate 2
```

### MoE (dual head + gate)

```bash
python train.py --arch moe --weights models/yolo26m.pt \
  --batch 12 --epochs 200 --name moe_v1 \
  --lr 0.01 --wd-start 0.0005 --wd-end 0.0 \
  --gamma-start 3.0 --gamma-end 1.0 \
  --aug-start-epoch 5 --aug-end-epoch 160 \
  --label-smoothing 0.1 --warmup-epochs 5 --grad-clip 1.0 \
  --cube-dir /mnt/HDD1/Project_Data/classes_full/classes --cube-p 0.5 \
  --val-interval 5 --accumulate 2
```

### Resume from checkpoint

```bash
python train.py --arch unified --resume runs/moe/unified_v1/weights/last.pt
```

## All Training Arguments (`--arch unified|moe` only)

| Argument | Default | Description |
|----------|---------|-------------|
| `--dota-data` | `data/dota.yaml` | DOTA data config |
| `--weights` | `models/yolo26m.pt` | Base YOLO weights |
| `--wd-start` | 0.0005 | Initial weight decay |
| `--wd-end` | 0.0 | Final weight decay (cosine annealed) |
| `--gamma-start` | 3.0 | Initial focal loss gamma |
| `--gamma-end` | 1.0 | Final focal loss gamma |
| `--aug-start-epoch` | 10 | Epoch to start ramping augmentations |
| `--aug-end-epoch` | 150 | Epoch when augmentations reach full strength |
| `--label-smoothing` | 0.05 | Target smoothing for TAL |
| `--warmup-epochs` | 5 | Linear LR warmup epochs |
| `--grad-clip` | 1.0 | Gradient clipping max norm |
| `--cube-p` | 0.5 | Cube aug initial p (overridden by 0.33→0.75 epoch ramp) |
| `--val-interval` | 5 | Validate every N epochs |
| `--no-inst-balance` | False | Disable per-instance loss weighting |
| `--rebuild-cache` | False | Force rebuild dataset cache |
| `--accumulate` | 2 | Gradient accumulation steps (effective batch = batch × accumulate) |

## All Training Arguments (`--arch standard` only)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `yolo26m` | Model size (e.g. `yolo26m`, `yolo26m-obb`) |
| `--task` | `obb` | Task: `detect` (HBB) or `obb` (oriented) |
| `--momentum` | 0.937 | SGD momentum |
| `--pretrained` | True | Start from pretrained weights |
| `--freeze` | 0 | Freeze first N backbone layers |
| `--patience` | 50 | Early stopping patience |
| `--class-offset` | 80 | Cube class offset (if using cube aug) |

## Common Arguments (all archs)

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `data/coco.yaml` | Data config |
| `--epochs` | 100 | Training epochs |
| `--batch` | 8 | Batch size |
| `--imgsz` | 640 | Input image size |
| `--lr` | 0.01 | Initial learning rate |
| `--cube-dir` | (see default) | Cube dice root directory |
| `--device` | `0` | CUDA device |
| `--workers` | 4 | DataLoader workers |
| `--project` | `runs/moe` | Output directory root |
| `--name` | `{arch}_v1` | Experiment name |
| `--resume` | None | Resume checkpoint path |

## Scheduling Details

`cos_f = (1 + cos(π * epoch / max_epochs)) / 2` — starts at 1, decays gently at first, drops faster mid‑training, plateaus at 0.

| Parameter | Start | End | Shape | Applies to |
|-----------|-------|-----|-------|------------|
| Learning rate | `--lr` | 0 | Cosine (+linear warmup) | unified, moe |
| Weight decay | `--wd-start` (0.0005) | `--wd-end` (0.0) | Cosine via `cos_f` | unified, moe |
| Focal gamma | 3.0 | 1.0 | Cosine via `cos_f` | unified, moe |
| Cube aug probability | 0.33 | 0.75 | Linear via `_pf` ramp | unified, moe |
| Aug strength (mosaic/mixup/HSV) | 0 at epoch 5 | 1.0 at epoch 160 | Linear via `_pf` ramp | unified, moe |
| Gradient accumulation | 1 | `--accumulate` (2) | Constant | unified, moe |

## Checkpoints

| File | Architecture | Saved When |
|------|-------------|------------|
| `last.pt` | All | Every epoch |
| `best.pt` | Unified | Lowest val loss |
| `best_gate.pt` | MoE | Highest gate accuracy |
| `epoch_N.pt` | unified, moe | Every 10 epochs |

## Evaluation

```bash
# Standard
python eval.py --arch standard --checkpoint runs/standard_obb/weights/best.pt \
  --data data/coco.yaml --task obb

# Unified
python eval.py --arch unified \
  --checkpoint runs/moe/unified_v1/weights/best.pt \
  --cube-dir /mnt/HDD1/Project_Data/classes_full/classes --cube-p 1.0

# MoE
python eval.py --arch moe \
  --checkpoint runs/moe/moe_v1/weights/best_gate.pt \
  --cube-dir /mnt/HDD1/Project_Data/classes_full/classes --cube-p 1.0
```

### Eval Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--arch` | `unified` | `standard`, `unified`, or `moe` |
| `--checkpoint` | (required) | Trained checkpoint |
| `--weights` | `models/yolo26m.pt` | Base YOLO weights (unified/moe) |
| `--conf` | 0.25 | Detection confidence threshold |
| `--max-det` | 300 | Max detections per image |
| `--num-val` | None | Limit validation images |
| `--cube-dir` | None | Cube augmentation for eval |
| `--cube-p` | 1.0 | Cube aug p for eval |

## Loss Formulation

### Unified
- Single `E2ELoss` with `BalancedFocalOBBLoss` over all 161 classes
- Per-class alpha: 1/√(class_freq), median-normalised

### MoE
- **Normal head**: `BalancedFocalOBBLoss` with per-class alpha (0–94)
- **Cube head**: `BalancedFocalOBBLoss` uniform weighting
- **Gate**: inverse-frequency weighted BCE
- **Cross-head balance**: each head weighted by instance count proportion

Loss weights: box=7.5, cls=1.0, dfl=1.5, angle=10.0. Higher cls weight accounts for 161-class imbalance; higher angle weight improves cube face orientation accuracy.

Both: focal gamma decays 3→1 (cosine), label smoothing 0.1, gradient clip 1.0.

## Augmentation Pipeline (unified/moe)

Applied on-the-fly in `MoEDataset.__getitem__`:

1. **Cube augment** — composite 1–5 random character images; probability ramps 0.33→0.75
2. **[Mosaic]** — 4 cubified images on 2× canvas (ramp 0→0.75)
3. **[MixUp]** — Beta(8,8) blend (ramp 0→0.5)
4. **RandomPerspective** — scale ±40%, translate ±10%, shear ±3°
5. **HSV jitter** — hue ±1.5%, sat ±70%, val ±40% (ramp 0→1)
6. **RandomFlip** — horizontal (p=0.5)

All augmentations ramp linearly from 0 at `aug_start_epoch` to full at `aug_end_epoch`.

## Class ID Map

| Domain | Arch | IDs | Notes |
|--------|------|-----|-------|
| COCO | unified / moe normal / standard | 0–79 | 80 classes |
| DOTA | unified / moe normal / standard | 80–94 | shifted +80 |
| Normal total | unified | 0–94 | — |
| Cubes | unified | 95–160 | shifted +95 |
| Cubes | moe cube head | 0–65 | stored internally, offset +95 for output |

## Pipeline Visualisation

```bash
python aug_data_pipeline_check.py --num-images 5 --seed 42
```

Saves 4-panel composites to `pipeline_vis/`.
