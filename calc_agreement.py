from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA_DIR = Path("dataset_cdw_v1")
ANN_DIR = DATA_DIR / "annotations"
STATS_DIR = DATA_DIR / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["mineral_waste", "wood", "metal", "mixed_waste", "machinery_containers"]
IMG_SIZE = 512


def load_coco_masks(json_path: Path, target_filenames: list[str]):
    """Перетворює полігони COCO JSON у покласові бінарні маски для списку зображень."""
    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    fname_to_img_id = {Path(img["file_name"]).name: img["id"] for img in coco["images"]}

    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    masks = {}
    for fname in target_filenames:
        img_id = fname_to_img_id.get(fname)
        per_class = {cls: np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8) for cls in CLASSES}
        if img_id is not None:
            for ann in anns_by_img.get(img_id, []):
                cls_name = cat_id_to_name.get(ann["category_id"])
                if cls_name not in per_class:
                    continue
                seg = ann.get("segmentation", [])
                if isinstance(seg, list):
                    mask_img = Image.fromarray(per_class[cls_name])
                    draw = ImageDraw.Draw(mask_img)
                    for poly in seg:
                        if len(poly) >= 6:
                            pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
                            draw.polygon(pts, outline=1, fill=1)
                    per_class[cls_name] = np.array(mask_img, dtype=np.uint8)
        masks[fname] = per_class
    return masks


overlap_df = pd.read_csv(DATA_DIR / "overlap_tiles.csv")
target_files = overlap_df["filename"].tolist()

masks_1 = load_coco_masks(ANN_DIR / "instances_annotator1.json", target_files)
masks_2 = load_coco_masks(ANN_DIR / "instances_annotator2.json", target_files)

rows = []
for cls in CLASSES:
    inter_total = 0
    union_total = 0
    sum_total = 0
    for fname in target_files:
        m1 = masks_1[fname][cls] > 0
        m2 = masks_2[fname][cls] > 0
        inter_total += np.logical_and(m1, m2).sum()
        union_total += np.logical_or(m1, m2).sum()
        sum_total += m1.sum() + m2.sum()

    iou = (inter_total / union_total) if union_total > 0 else np.nan
    dice = (2 * inter_total / sum_total) if sum_total > 0 else np.nan
    rows.append({
        "class": cls,
        "pixels_pass1": int(sum(masks_1[f][cls].sum() for f in target_files)),
        "pixels_pass2": int(sum(masks_2[f][cls].sum() for f in target_files)),
        "IoU": round(float(iou), 4) if not np.isnan(iou) else None,
        "Dice_F1": round(float(dice), 4) if not np.isnan(dice) else None,
    })

res_df = pd.DataFrame(rows)
res_df.to_csv(STATS_DIR / "agreement_metrics.csv", index=False)
print("=== Між-прохідна узгодженість (30 спільних плиток) ===")
print(res_df.to_string(index=False))
print(f"\nСередній mIoU по активних класах: {res_df['IoU'].mean():.4f}")
print(f"Середній mDice (F1) по активних класах: {res_df['Dice_F1'].mean():.4f}")

tile_diffs = []
for fname in target_files:
    inter_all, union_all = 0, 0
    for cls in CLASSES:
        m1 = masks_1[fname][cls] > 0
        m2 = masks_2[fname][cls] > 0
        inter_all += np.logical_and(m1, m2).sum()
        union_all += np.logical_or(m1, m2).sum()
    tile_iou = (inter_all / union_all) if union_all > 0 else 1.0
    tile_diffs.append({"filename": fname, "tile_IoU": round(float(tile_iou), 4)})

diff_df = pd.DataFrame(tile_diffs).sort_values("tile_IoU")
diff_df.to_csv(STATS_DIR / "arbitration_candidates.csv", index=False)
print("\n=== Топ-5 плиток із найнижчим IoU (пріоритетні для арбітражу) ===")
print(diff_df.head(5).to_string(index=False))