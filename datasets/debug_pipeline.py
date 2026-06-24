import json
import copy
import cv2
import numpy as np
import torch
from functools import lru_cache
from pathlib import Path


_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
]


def _get_labels_from_dict(data):
    """Extract (cls, bboxes_xywh_norm) from a transform data dict in any format."""
    cls = data.get("cls")
    if cls is None or (hasattr(cls, "__len__") and len(cls) == 0):
        return np.empty((0, 1)), np.empty((0, 4))

    # bboxes can be in "bboxes" key (after Format) or in instances.bboxes
    bboxes = data.get("bboxes")
    if bboxes is None:
        instances = data.get("instances")
        if instances is not None and hasattr(instances, "bboxes"):
            bboxes = instances.bboxes
        else:
            return np.asarray(cls).reshape(-1, 1), np.empty((0, 4))

    return cls, bboxes


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_bbox(img, cls_id, bbox, color, class_names, is_obb=False):
    h, w = img.shape[:2]
    nm = class_names.get(str(cls_id), str(cls_id)) if class_names else str(cls_id)
    if is_obb:
        angle = bbox[4].item() if hasattr(bbox[4], 'item') else bbox[4]
        cx, cy, bw, bh = [x.item() if hasattr(x, 'item') else x for x in bbox[:4]]
        cx *= w; cy *= h; bw *= w; bh *= h
        rect = ((cx, cy), (bw, bh), angle * 180 / 3.14159)
        box = cv2.boxPoints(rect)
        box = box.astype(np.int32)
        cv2.polylines(img, [box], True, color, 2)
        cv2.putText(img, nm, (int(cx - bw/2), max(int(cy - bh/2 - 4), 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    else:
        xc, yc, bw, bh = [x.item() if hasattr(x, 'item') else x for x in bbox]
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, nm, (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _draw_labels_on_bgr(img_bgr, cls_arr, bboxes_xywh, class_names):
    """Draw boxes on a BGR numpy image. bboxes in normalized xywh format."""
    h, w = img_bgr.shape[:2]
    overlay = img_bgr.copy()
    is_obb = bboxes_xywh.shape[1] == 5 if hasattr(bboxes_xywh, 'shape') else False
    for i in range(len(cls_arr)):
        cls_id = int(cls_arr[i].item())
        bbox = bboxes_xywh[i]
        color = _COLORS[cls_id % len(_COLORS)]
        _draw_bbox(overlay, cls_id, bbox, color, class_names, is_obb=is_obb)
    return overlay


def _draw_labels_on_tensor(tensor_img, cls_arr, bboxes_xywh, class_names):
    """Draw boxes on a CxHxW tensor image. bboxes in normalized xywh format."""
    img = tensor_img.permute(1, 2, 0).cpu().numpy() * 255
    img = img.astype(np.uint8).copy()
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    is_obb = bboxes_xywh.shape[1] == 5 if hasattr(bboxes_xywh, 'shape') else False
    for i in range(len(cls_arr)):
        cls_id = int(cls_arr[i].item())
        bbox = bboxes_xywh[i]
        color = _COLORS[cls_id % len(_COLORS)]
        _draw_bbox(img, cls_id, bbox, color, class_names, is_obb=is_obb)
    return img


def _render_data_to_bgr(data, class_names):
    """Convert any transform data dict to a labeled BGR image (numpy)."""
    img = data.get("img")
    if img is None:
        return None

    cls_arr, bboxes = _get_labels_from_dict(data)
    has_labels = len(cls_arr) > 0 and len(bboxes) > 0

    if isinstance(img, torch.Tensor):
        if has_labels:
            return _draw_labels_on_tensor(img, cls_arr, bboxes, class_names)
        rgb = img.permute(1, 2, 0).cpu().numpy() * 255
        return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        if has_labels:
            return _draw_labels_on_bgr(img, cls_arr, bboxes, class_names)
        return img.copy()


# ---------------------------------------------------------------------------
# COCO JSON → YOLO label loader
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_coco_json(json_path):
    with open(json_path) as f:
        return json.load(f)


def _build_coco_index(coco):
    name_to_id = {}
    id_to_name = {}
    for img in coco["images"]:
        fid = img["file_name"]
        name_to_id[fid] = img["id"]
        id_to_name[img["id"]] = fid
    return name_to_id, id_to_name


def _build_category_map(coco):
    sorted_cats = sorted(coco["categories"], key=lambda c: c["id"])
    return {cat["id"]: i for i, cat in enumerate(sorted_cats)}


def load_coco_labels_for_image(json_path, image_filename):
    coco = _load_coco_json(json_path)

    name_to_id, id_to_name = _build_coco_index(coco)
    cat_map = _build_category_map(coco)

    img_id = name_to_id.get(image_filename)
    if img_id is None:
        return np.empty((0, 5), dtype=np.float32)

    img_annotations = []
    for ann in coco["annotations"]:
        if ann["image_id"] == img_id:
            img_annotations.append(ann)

    if not img_annotations:
        return np.empty((0, 5), dtype=np.float32)

    img_w = img_h = None
    for img in coco["images"]:
        if img["id"] == img_id:
            img_w, img_h = img["width"], img["height"]
            break

    labels = []
    for ann in img_annotations:
        cls_id = cat_map.get(ann["category_id"])
        if cls_id is None:
            continue
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2) / img_w
        cy = (y + h / 2) / img_h
        nw = w / img_w
        nh = h / img_h
        labels.append([cls_id, cx, cy, nw, nh])

    return np.array(labels, dtype=np.float32).reshape(-1, 5)


# ---------------------------------------------------------------------------
# Debug pipeline entry point
# ---------------------------------------------------------------------------

def _step_name(transform_name):
    """Clean up transform names for filenames."""
    return transform_name.replace("(", "").replace(")", "")


def run_pipeline_debug(im_file, output_dir="debug_info",
                       raw_img=None, raw_labels=None,
                       class_names=None,
                       pre_transform=None,
                       intermediate=None,
                       batch_label=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    prefix = batch_label or (im_file.stem if isinstance(im_file, Path) else Path(im_file).stem)

    if class_names is None:
        class_names = {}

    info = {"image_file": str(im_file), "prefix": prefix}

    # ---------- Step 0: original ----------
    raw_labels_np = np.asarray(raw_labels, dtype=np.float32).reshape(-1, 5) if raw_labels is not None else np.empty((0, 5), dtype=np.float32)
    raw_vis = _draw_labels_on_bgr(raw_img, raw_labels_np[:, 0], raw_labels_np[:, 1:5], class_names) if len(raw_labels_np) > 0 else raw_img.copy()
    step0 = f"{prefix}_step0_original.jpg"
    cv2.imwrite(str(out / step0), raw_vis)
    info["step0"] = {"name": "original", "objects": len(raw_labels_np)}
    print(f"  Saved {step0}  ({len(raw_labels_np)} objects)")

    # ---------- Step 1: cubification ----------
    if pre_transform is not None:
        cub_vis = _render_data_to_bgr(pre_transform, class_names)
        if cub_vis is not None:
            step1 = f"{prefix}_step1_cubification.jpg"
            cv2.imwrite(str(out / step1), cub_vis)

            n_coco = len(raw_labels_np)
            n_total = len(pre_transform.get("cls", []))
            info["step1"] = {"name": "cubification", "objects": n_total, "cubes_added": n_total - n_coco}
            print(f"  Saved {step1}  ({n_total} objects, {n_total - n_coco} cubes)")
    else:
        info["step1"] = None

    # ---------- Steps 2+: transforms ----------
    if intermediate:
        info["steps"] = []
        for step_num, (name, data) in enumerate(intermediate, start=2):
            vis = _render_data_to_bgr(data, class_names)
            if vis is None:
                continue
            fname = f"{prefix}_step{step_num}_{_step_name(name)}.jpg"
            cv2.imwrite(str(out / fname), vis)
            n_objs = len(data.get("cls", []))
            info["steps"].append({"step": step_num, "name": name, "objects": n_objs, "file": fname})
            print(f"  Saved {fname}  ({n_objs} objects)")

        # Last step → also save as _transformed
        if info["steps"]:
            last = info["steps"][-1]
            trans_name = f"{prefix}_transformed.jpg"
            cv2.imwrite(str(out / trans_name), cv2.imread(str(out / last["file"])))
            print(f"  Saved {trans_name}")

    # ---------- Write pipeline info ----------
    info_file = out / f"pipeline_info_{prefix}.json"
    with open(info_file, "w") as f:
        json.dump(info, f, indent=2, default=str)

    print(f"  → Output in {out}/")
    return info
