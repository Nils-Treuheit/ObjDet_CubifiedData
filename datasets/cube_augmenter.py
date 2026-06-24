import os
import random
import cv2
import numpy as np


def parse_cube_base_angle(filename):
    base_name = os.path.splitext(os.path.basename(filename))[0]
    parts = base_name.split('_')
    try:
        return float(parts[2])
    except (IndexError, ValueError):
        return 0.0


def _detect_bg_from_folder(folder_name):
    name = os.path.basename(folder_name)
    parts = name.rsplit("_", 1)
    if len(parts) == 2 and parts[1].upper() == "W":
        return "white"
    return "black"


def _create_alpha_from_bg(image, bg_type):
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = 255
    return bgra


class OnTheFlyCubeAugmentation:
    def __init__(self, dice_root_dir, min_scale=0.05, max_scale=0.25,
                 min_cubes=1, max_cubes=5, p=0.5, max_attempts=5,
                 class_offset=None, obb_mode=False):
        self.dice_root_dir = dice_root_dir
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.min_cubes = min_cubes
        self.max_cubes = max_cubes
        self.p = p
        self.max_attempts = max_attempts
        self.class_offset = class_offset
        self.obb_mode = obb_mode

        self.cat_to_images = {}
        self.cat_bg_type = {}
        if os.path.exists(dice_root_dir):
            subfolders = sorted(
                f for f in os.listdir(dice_root_dir)
                if os.path.isdir(os.path.join(dice_root_dir, f))
            )
            for idx, folder in enumerate(subfolders):
                cube_class_id = idx + (class_offset if class_offset is not None else 0)
                folder_path = os.path.join(dice_root_dir, folder)
                imgs = [
                    os.path.join(folder_path, i)
                    for i in os.listdir(folder_path)
                    if i.lower().endswith((".png", ".jpg", ".jpeg"))
                ]
                if imgs:
                    self.cat_to_images[cube_class_id] = imgs
                    self.cat_bg_type[cube_class_id] = _detect_bg_from_folder(folder)

        self.available_cube_ids = list(self.cat_to_images.keys())

    def _rotate_image(self, img, angle):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        cos, sin = np.abs(M[0, 0]), np.abs(M[0, 1])
        nw, nh = int((h * sin) + (w * cos)), int((h * cos) + (w * sin))
        M[0, 2] += (nw / 2) - (w / 2)
        M[1, 2] += (nh / 2) - (h / 2)
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        return cv2.warpAffine(
            img, M, (nw, nh), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )

    def _get_tight_bbox_and_corners(self, img):
        if img.shape[2] != 4:
            h, w = img.shape[:2]
            return (0, 0, w, h), [[0, 0], [w, 0], [w, h], [0, h]]
        alpha = img[:, :, 3]
        pts = cv2.findNonZero(alpha)
        if pts is None:
            h, w = img.shape[:2]
            return (0, 0, w, h), [[0, 0], [w, 0], [w, h], [0, h]]
        rect = cv2.boundingRect(pts)
        return rect[0:4], cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32).tolist()

    def _get_intersection_area(self, boxA, boxB):
        xA1, yA1, xA2, yA2 = boxA[0], boxA[1], boxA[0] + boxA[2], boxA[1] + boxA[3]
        xB1, yB1, xB2, yB2 = boxB[0], boxB[1], boxB[0] + boxB[2], boxB[1] + boxB[3]
        return float(max(0, min(xA2, xB2) - max(xA1, xB1)) * max(0, min(yA2, yB2) - max(yA1, yB1)))

    def _overlay(self, bg, ol, x, y):
        bh, bw = bg.shape[:2]
        oh, ow = ol.shape[:2]
        if x >= bw or y >= bh or x + ow <= 0 or y + oh <= 0:
            return bg
        x1, y1, x2, y2 = max(0, x), max(0, y), min(bw, x + ow), min(bh, y + oh)
        ox1, oy1 = x1 - x, y1 - y
        ol_crop = ol[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)]
        alpha = ol_crop[:, :, 3] / 255.0
        for c in range(3):
            bg[y1:y2, x1:x2, c] = (
                alpha * ol_crop[:, :, c] + (1.0 - alpha) * bg[y1:y2, x1:x2, c]
            )
        return bg

    def _yolo_to_corners(self, labels_norm, img_w, img_h):
        obb_list = []
        for lbl in labels_norm:
            cls_id = int(lbl[0])
            n_coords = len(lbl) - 1
            if n_coords == 4:
                xc, yc, w, h = lbl[1] * img_w, lbl[2] * img_h, lbl[3] * img_w, lbl[4] * img_h
                x1, y1 = (xc - w / 2), (yc - h / 2)
                x2, y2 = (xc + w / 2), (yc - h / 2)
                x3, y3 = (xc + w / 2), (yc + h / 2)
                x4, y4 = (xc - w / 2), (yc + h / 2)
                obb_list.append([cls_id, x1, y1, x2, y2, x3, y3, x4, y4])
            elif n_coords == 8:
                obb_list.append([cls_id] + [c * img_w if i % 2 == 0 else c * img_h for i, c in enumerate(lbl[1:])])
        return obb_list

    def _hbb_from_obb(self, corners, img_w, img_h):
        xs = corners[0::2]
        ys = corners[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        xc = (x_min + x_max) / 2.0 / img_w
        yc = (y_min + y_max) / 2.0 / img_h
        bw = (x_max - x_min) / img_w
        bh = (y_max - y_min) / img_h
        return [xc, yc, bw, bh]

    def __call__(self, image, labels):
        if not self.available_cube_ids or random.random() > self.p:
            return image, labels

        bg_h, bg_w = image.shape[:2]
        augmented_image = image.copy()

        obb_inputs = self._yolo_to_corners(labels, bg_w, bg_h)

        if self.obb_mode:
            new_labels = [[lbl[0]] + [c / bg_w if i % 2 == 0 else c / bg_h for i, c in enumerate(lbl[1:])] for lbl in obb_inputs]
        else:
            new_labels = list(labels)

        original_boxes = []
        for lbl in obb_inputs:
            pts_x = [lbl[1], lbl[3], lbl[5], lbl[7]]
            pts_y = [lbl[2], lbl[4], lbl[6], lbl[8]]
            x_min, x_max = min(pts_x), max(pts_x)
            y_min, y_max = min(pts_y), max(pts_y)
            original_boxes.append([x_min, y_min, x_max - x_min, y_max - y_min])

        newly_placed_cubes = []
        num_cubes = random.randint(self.min_cubes, self.max_cubes)

        for _ in range(num_cubes):
            chosen_cls = random.choice(self.available_cube_ids)
            dice_path = random.choice(self.cat_to_images[chosen_cls])
            dice_img = cv2.imread(dice_path, cv2.IMREAD_UNCHANGED)
            if dice_img is None:
                continue

            bg_type = self.cat_bg_type.get(chosen_cls, "black")
            if dice_img.shape[2] == 3:
                dice_img = _create_alpha_from_bg(dice_img, bg_type)

            base_angle = parse_cube_base_angle(dice_path)
            add_rot = random.randint(0, 360)
            total_angle = (base_angle + add_rot) % 360
            dice_img = self._rotate_image(dice_img, add_rot)

            t_w = int(bg_w * random.uniform(self.min_scale, self.max_scale))
            dice_img = cv2.resize(
                dice_img,
                (t_w, int(t_w * (dice_img.shape[0] / dice_img.shape[1]))),
                interpolation=cv2.INTER_AREA,
            )

            (tx, ty, tw, th), local_corners = self._get_tight_bbox_and_corners(dice_img)
            ol_h, ol_w = dice_img.shape[:2]

            success = False
            for attempt in range(self.max_attempts):
                rx = random.randint(0, max(1, bg_w - ol_w))
                ry = random.randint(0, max(1, bg_h - ol_h))
                cand_box = [rx + tx, ry + ty, tw, th]

                fail_orig = False
                for ob in original_boxes:
                    o_area = ob[2] * ob[3]
                    if o_area <= 0:
                        continue
                    exist_overlap = sum(
                        self._get_intersection_area(pc, ob) for pc in newly_placed_cubes
                    )
                    if (exist_overlap + self._get_intersection_area(cand_box, ob)) / o_area > 0.25:
                        fail_orig = True
                        break
                if fail_orig:
                    continue

                cube_area = tw * th
                if cube_area <= 0:
                    continue
                total_cube_inter = 0.0
                fail_cube = False
                for pc in newly_placed_cubes:
                    pc_area = pc[2] * pc[3]
                    if pc_area <= 0:
                        continue
                    inter = self._get_intersection_area(cand_box, pc)
                    if inter / pc_area > 0.25:
                        fail_cube = True
                        break
                    total_cube_inter += inter
                if fail_cube or (total_cube_inter / cube_area > 0.50):
                    continue

                augmented_image = self._overlay(augmented_image, dice_img, rx, ry)
                newly_placed_cubes.append(cand_box)

                world_corners = [[pt[0] + rx, pt[1] + ry] for pt in local_corners]
                if self.obb_mode:
                    obb_line = [chosen_cls]
                    for pt in world_corners:
                        obb_line.extend([pt[0] / bg_w, pt[1] / bg_h])
                    new_labels.append(obb_line)
                else:
                    xs = [pt[0] for pt in world_corners]
                    ys = [pt[1] for pt in world_corners]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    xc = (x_min + x_max) / 2.0 / bg_w
                    yc = (y_min + y_max) / 2.0 / bg_h
                    bw = (x_max - x_min) / bg_w
                    bh = (y_max - y_min) / bg_h
                    new_labels.append([chosen_cls, xc, yc, bw, bh])
                success = True
                break

            if not success:
                break

        return augmented_image, np.array(new_labels)
