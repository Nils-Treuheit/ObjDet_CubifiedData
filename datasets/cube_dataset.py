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


def wrap_dataset_with_cubes(dataset, cube_augmenter):
    orig_get_image = dataset.get_image_and_label

    def get_with_cubes(self, index):
        data = orig_get_image(index)
        img = data["img"]

        yolo_labels = _extract_yolo_labels(data)
        img, aug_labels = cube_augmenter(img, yolo_labels)
        data["img"] = img

        seg_dim = 1000
        instances = data.get("instances")
        if instances is not None and instances.segments is not None and len(instances.segments) > 0:
            seg_dim = instances.segments.shape[1]

        if len(aug_labels) > 0:
            new_cls = aug_labels[:, 0:1].astype(np.float32)
            new_bboxes = aug_labels[:, 1:5].astype(np.float32)
            data["cls"] = new_cls
            data["instances"] = Instances(
                bboxes=new_bboxes,
                segments=np.zeros((0, seg_dim, 2), dtype=np.float32),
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
