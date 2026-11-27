from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
OVERLAP_DIR = DATA_DIR / "overlap_30"
ANN_DIR = DATA_DIR / "annotations"
ANN_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    {"id": 1, "name": "mineral_waste", "supercategory": "cdw"},
    {"id": 2, "name": "wood", "supercategory": "cdw"},
    {"id": 3, "name": "metal", "supercategory": "cdw"},
    {"id": 4, "name": "mixed_waste", "supercategory": "cdw"},
    {"id": 5, "name": "machinery_containers", "supercategory": "cdw"},
]
ID_TO_NAME = {c["id"]: c["name"] for c in CATEGORIES}
MIN_AREA_PX = 450


def classify_lab_hsv(bgr_crop, mask):
    """Альтернативний класифікатор у просторі CIELAB + HSV для незалежного контрольного проходу."""
    m = mask > 0
    if np.sum(m) < MIN_AREA_PX:
        return None

    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)

    l_vals, a_vals, b_vals = lab[:, :, 0][m], lab[:, :, 1][m], lab[:, :, 2][m]
    h_vals, s_vals, v_vals = hsv[:, :, 0][m], hsv[:, :, 1][m], hsv[:, :, 2][m]

    h_mean, s_mean, v_mean = float(np.mean(h_vals)), float(np.mean(s_vals)), float(np.mean(v_vals))
    l_std, s_std = float(np.std(l_vals)), float(np.std(s_vals))
    a_mean, b_mean = float(np.mean(a_vals)), float(np.mean(b_vals))

    # Відсіюємо рослинність (низький канал 'a' у CIELAB) і тіні
    if a_mean < 121 and s_mean > 38:
        return None
    if v_mean < 48 or (l_std < 16 and s_std < 11):
        return None

    # 1. Техніка / контейнери (висока насиченість кольору)
    if s_mean > 108 and l_std < 52:
        return 5  # machinery_containers

    # 2. Деревина (теплий зсув у канал 'b' CIELAB)
    if b_mean > 136 and 124 <= a_mean <= 142 and s_mean >= 42 and l_std < 46:
        return 2  # wood

    # 3. Метали (холодний синюватий зсув b < 126 або виражена іржа a > 142 з контрастом)
    if (b_mean < 125 and s_mean > 30 and l_std > 36) or (a_mean > 142 and s_mean > 80 and l_std > 38):
        return 3  # metal

    # 4. Змішані відходи (висока неоднорідність яскравості та насиченості)
    if l_std > 44 or s_std > 29:
        return 4  # mixed_waste

    # 5. Мінеральні відходи (нейтрально-сірі або цегляні текстури)
    if s_mean < 58 and 105 <= v_mean <= 235:
        return 1  # mineral_waste

    return None


def segment_pass2(img_path: Path):
    """Незалежна сегментація через градієнт Собеля та адаптивну бінаризацію."""
    bgr = cv2.imread(str(img_path))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_smooth = cv2.GaussianBlur(mag, (15, 15), 0)
    mag_u8 = np.clip(mag_smooth * 1.8, 0, 255).astype(np.uint8)

    _, binary = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objs = []
    lm_shapes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA_PX or area > 512 * 512 * 0.42:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 20 or h < 20:
            continue

        approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)
        if len(approx) < 4:
            continue

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [approx - [x, y]], -1, 255, thickness=-1)

        cat_id = classify_lab_hsv(bgr[y : y + h, x : x + w], mask)
        if cat_id is None:
            continue

        objs.append({
            "category_id": cat_id,
            "segmentation": [approx.reshape(-1).astype(float).tolist()],
            "area": round(float(area), 2),
            "bbox": [float(x), float(y), float(w), float(h)],
            "iscrowd": 0,
            "attributes": {"uncertain": False},
        })

        lm_shapes.append({
            "label": ID_TO_NAME[cat_id],
            "points": [[float(pt[0][0]), float(pt[0][1])] for pt in approx],
            "group_id": None,
            "description": "uncertain=false",
            "shape_type": "polygon",
            "flags": {"uncertain": False},
        })

    # Зберігаємо JSON для перегляду у LabelMe
    lm_json_path = img_path.with_suffix(".json")
    with open(lm_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "version": "5.5.0",
            "flags": {},
            "shapes": lm_shapes,
            "imagePath": img_path.name,
            "imageData": None,
            "imageHeight": 512,
            "imageWidth": 512,
        }, f, ensure_ascii=False, indent=2)

    return objs


df = pd.read_csv(DATA_DIR / "overlap_tiles.csv")
images_coco, annotations_coco = [], []
ann_id = 1

for idx, fname in enumerate(df["filename"], start=1):
    images_coco.append({"id": idx, "file_name": fname, "width": 512, "height": 512})
    for obj in segment_pass2(OVERLAP_DIR / fname):
        obj["id"] = ann_id
        obj["image_id"] = idx
        annotations_coco.append(obj)
        ann_id += 1

out_path = ANN_DIR / "instances_annotator2.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({
        "info": {"description": "CDW Dataset - Pass 2 CIELAB/Sobel (30 control tiles)", "version": "1.0"},
        "licenses": [{"id": 1, "name": "CC BY 4.0"}],
        "categories": CATEGORIES,
        "images": images_coco,
        "annotations": annotations_coco,
    }, f, ensure_ascii=False, indent=2)

print(f"Готово! Збережено {out_path} та 30 JSON-файлів у {OVERLAP_DIR}/ ({len(annotations_coco)} полігонів).")