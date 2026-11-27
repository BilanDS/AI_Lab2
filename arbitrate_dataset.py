from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
ANN_DIR = DATA_DIR / "annotations"
STATS_DIR = DATA_DIR / "stats"

with open(ANN_DIR / "instances_annotator1.json", "r", encoding="utf-8") as f:
    coco1 = json.load(f)

with open(ANN_DIR / "instances_annotator2.json", "r", encoding="utf-8") as f:
    coco2 = json.load(f)

overlap_df = pd.read_csv(DATA_DIR / "overlap_tiles.csv")
overlap_files = set(overlap_df["filename"].tolist())

# Будуємо індекс полігонів другого проходу по іменах файлів для узгодження на 30 спільних плитках
id2_to_fname = {img["id"]: Path(img["file_name"]).name for img in coco2["images"]}
anns2_by_fname = {}
for ann in coco2["annotations"]:
    fname = id2_to_fname[ann["image_id"]]
    anns2_by_fname.setdefault(fname, []).append(ann)

id1_to_fname = {img["id"]: Path(img["file_name"]).name for img in coco1["images"]}

final_annotations = []
new_ann_id = 1
uncertain_count = 0
removed_noise = 0

for ann in coco1["annotations"]:
    fname = id1_to_fname[ann["image_id"]]
    area = ann["area"]
    cat_id = ann["category_id"]

    # Правило арбітражу v1.1:
    # 1. Підвищуємо мінімальний поріг площі для рідкісного класу machinery_containers (id=5) до 900 пкс
    if cat_id == 5 and area < 900:
        removed_noise += 1
        continue

    # 2. На 30 контрольних плитках перевіряємо підтвердження другим проходом:
    #    якщо полігон малий (< 1200 пкс) і не має жодного аналога у Pass 2 на цій плитці — відсіюємо як прикордонний шум;
    #    якщо полігон великий, але клас не збігається з Pass 2 — позначаємо атрибутом uncertain=True.
    is_uncertain = False
    if fname in overlap_files:
        pass2_objs = anns2_by_fname.get(fname, [])
        if not pass2_objs and area < 1200:
            removed_noise += 1
            continue
        pass2_cats = {o["category_id"] for o in pass2_objs}
        if pass2_cats and cat_id not in pass2_cats:
            is_uncertain = True

    if is_uncertain:
        uncertain_count += 1

    clean_ann = dict(ann)
    clean_ann["id"] = new_ann_id
    clean_ann["attributes"] = {"uncertain": is_uncertain}
    final_annotations.append(clean_ann)
    new_ann_id += 1

coco_v1 = {
    "info": {
        "description": "CDW UAV Segmentation Dataset v1.0 (Arbitrated Ground Truth)",
        "version": "1.0",
        "guideline_version": "v1.1",
    },
    "licenses": coco1["licenses"],
    "categories": coco1["categories"],
    "images": coco1["images"],
    "annotations": final_annotations,
}

out_v1 = ANN_DIR / "instances_v1.json"
with open(out_v1, "w", encoding="utf-8") as f:
    json.dump(coco_v1, f, ensure_ascii=False, indent=2)

print("=== Результати арбітражу (instances_v1.json) ===")
print(f"Початкових полігонів (Pass 1): {len(coco1['annotations'])}")
print(f"Відсіяно прикордонного шуму за правилами v1.1: {removed_noise}")
print(f"Позначено прапорцем uncertain=True: {uncertain_count}")
print(f"Фінальна кількість полігонів в instances_v1.json: {len(final_annotations)}")