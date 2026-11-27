from __future__ import annotations
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
ANN_DIR = DATA_DIR / "annotations"
ANN_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    {"id": 1, "name": "mineral_waste", "supercategory": "cdw"},
    {"id": 2, "name": "wood", "supercategory": "cdw"},
    {"id": 3, "name": "metal", "supercategory": "cdw"},
    {"id": 4, "name": "mixed_waste", "supercategory": "cdw"},
    {"id": 5, "name": "machinery_containers", "supercategory": "cdw"},
]
NAME_TO_ID = {c["name"]: c["id"] for c in CATEGORIES}


def convert_folder_to_coco(img_folder: Path, file_list: list[str], out_json: Path, desc: str):
    images_coco = []
    annotations_coco = []
    ann_id = 1

    for idx, fname in enumerate(file_list, start=1):
        img_path = img_folder / fname
        json_path = img_path.with_suffix(".json")

        images_coco.append({
            "id": idx,
            "file_name": fname,
            "width": 512,
            "height": 512,
        })

        if not json_path.exists():
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            lm = json.load(f)

        for shape in lm.get("shapes", []):
            label = shape.get("label")
            if label not in NAME_TO_ID:
                continue

            pts = np.array(shape.get("points", []), dtype=np.float32)
            if len(pts) < 3:
                continue

            area = float(cv2.contourArea(pts))
            if area <= 0:
                continue

            x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
            poly_flat = pts.reshape(-1).astype(float).tolist()
            is_uncertain = bool(shape.get("flags", {}).get("uncertain", False))

            annotations_coco.append({
                "id": ann_id,
                "image_id": idx,
                "category_id": NAME_TO_ID[label],
                "segmentation": [poly_flat],
                "area": round(area, 2),
                "bbox": [float(x), float(y), float(w), float(h)],
                "iscrowd": 0,
                "attributes": {"uncertain": is_uncertain},
            })
            ann_id += 1

    coco_data = {
        "info": {"description": desc, "version": "1.0"},
        "licenses": [{"id": 1, "name": "CC BY 4.0"}],
        "categories": CATEGORIES,
        "images": images_coco,
        "annotations": annotations_coco,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, ensure_ascii=False, indent=2)

    print(f"Збережено {out_json}: {len(images_coco)} зображень, {len(annotations_coco)} полігонів.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if mode == "main":
        df = pd.read_csv(DATA_DIR / "manifest.csv")
        convert_folder_to_coco(
            DATA_DIR / "images",
            df["filename"].tolist(),
            ANN_DIR / "instances_annotator1.json",
            "CDW Dataset - Annotator 1 (150 tiles)",
        )
    elif mode == "overlap":
        df = pd.read_csv(DATA_DIR / "overlap_tiles.csv")
        convert_folder_to_coco(
            DATA_DIR / "overlap_30",
            df["filename"].tolist(),
            ANN_DIR / "instances_annotator2.json",
            "CDW Dataset - Annotator 2 Control Pass (30 tiles)",
        )