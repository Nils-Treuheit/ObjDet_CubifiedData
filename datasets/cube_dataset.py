import types

import numpy as np
from ultralytics.utils.instance import Instances


def _extract_yolo_labels(data):
    cls_arr = data.get("cls")
    if cls_arr is None or (hasattr(cls_arr, "__len__") and len(cls_arr) == 0):
        return np.empty((0, 5), dtype=np.float32)

    cls_arr = np.asarray(cls_arr).reshape(-1)
    instances = data.get("instances")
    if instances is not None and len(instances) > 0:
        bboxes = instances.bboxes
    elif data.get("bboxes") is not None and len(data["bboxes"]) > 0:
        bboxes = np.asarray(data["bboxes"]).reshape(-1, 4)
    else:
        return np.empty((0, 5), dtype=np.float32)

    return np.concatenate(
        [cls_arr.reshape(-1, 1).astype(np.float32), bboxes.reshape(-1, 4).astype(np.float32)],
        axis=1,
    )


def _extract_yolo_labels_obb(data):
    cls_arr = data.get("cls")
    has_labels = cls_arr is not None and (hasattr(cls_arr, "__len__") and len(cls_arr) > 0)
    if not has_labels:
        return np.empty((0, 9), dtype=np.float32)

    cls_arr = np.asarray(cls_arr).reshape(-1)
    instances = data.get("instances")
    if instances is not None and len(instances) > 0:
        segments = instances.segments
        if segments is not None and len(segments) > 0:
            seg_flat = segments.reshape(len(segments), -1)
            return np.concatenate(
                [cls_arr.reshape(-1, 1).astype(np.float32), seg_flat.astype(np.float32)],
                axis=1,
            )
        # Fall back to bboxes if no segments (HBB -> OBB conversion)
        bboxes = instances.bboxes
        if bboxes is not None and len(bboxes) > 0:
            bboxes = np.asarray(bboxes).reshape(-1, 4)
            n = len(bboxes)
            obb_list = np.zeros((n, 9), dtype=np.float32)
            obb_list[:, 0] = cls_arr
            for i in range(n):
                xc, yc, bw, bh = bboxes[i]
                x1 = xc - bw / 2; y1 = yc - bh / 2
                x2 = xc + bw / 2; y2 = yc + bh / 2
                obb_list[i, 1:] = [x1, y1, x2, y1, x2, y2, x1, y2]
            return obb_list
    return np.empty((0, 9), dtype=np.float32)


def wrap_dataset_with_cubes(dataset, cube_augmenter):
    orig_get_image = dataset.get_image_and_label

    def get_with_cubes(self, index):
        data = orig_get_image(index)
        img = data["img"]

        if cube_augmenter.obb_mode:
            yolo_labels = _extract_yolo_labels_obb(data)
        else:
            yolo_labels = _extract_yolo_labels(data)

        img, aug_labels = cube_augmenter(img, yolo_labels)
        data["img"] = img

        seg_dim = 1000
        instances = data.get("instances")
        if instances is not None and instances.segments is not None and len(instances.segments) > 0:
            seg_dim = instances.segments.shape[1]

        if len(aug_labels) > 0:
            new_cls = aug_labels[:, 0:1].astype(np.float32)
            if cube_augmenter.obb_mode:
                n = len(aug_labels)
                new_segs = aug_labels[:, 1:9].reshape(n, 4, 2).astype(np.float32)
                xs = aug_labels[:, 1:9:2]
                ys = aug_labels[:, 2:9:2]
                x_min = xs.min(axis=1, keepdims=True)
                x_max = xs.max(axis=1, keepdims=True)
                y_min = ys.min(axis=1, keepdims=True)
                y_max = ys.max(axis=1, keepdims=True)
                cx = ((x_min + x_max) / 2).astype(np.float32)
                cy = ((y_min + y_max) / 2).astype(np.float32)
                bw = (x_max - x_min).astype(np.float32)
                bh = (y_max - y_min).astype(np.float32)
                new_bboxes = np.concatenate([cx, cy, bw, bh], axis=1)
            else:
                new_bboxes = aug_labels[:, 1:5].astype(np.float32)
                new_segs = np.zeros((0, seg_dim, 2), dtype=np.float32)

            data["cls"] = new_cls
            data["instances"] = Instances(
                bboxes=new_bboxes,
                segments=new_segs,
                keypoints=None,
                bbox_format="xywh",
                normalized=True,
            )
        else:
            data["cls"] = np.empty((0, 1), dtype=np.float32)
            data["instances"] = Instances(
                bboxes=np.empty((0, 4), dtype=np.float32),
                segments=np.zeros((0, seg_dim, 2), dtype=np.float32),
                keypoints=None,
                bbox_format="xywh",
                normalized=True,
            )
        return data

    dataset.get_image_and_label = types.MethodType(get_with_cubes, dataset)
    return dataset
