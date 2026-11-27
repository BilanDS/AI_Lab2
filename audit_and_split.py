from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
ANN_DIR = DATA_DIR / "annotations"
STATS_DIR = DATA_DIR / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)

with open(ANN_DIR / "instances_v1.json", "r", encoding="utf-8") as f:
    coco = json.load(f)

manifest_df = pd.read_csv(DATA_DIR / "manifest.csv")
cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
img_id_to_fname = {img["id"]: img["file_name"] for img in coco["images"]}

invalid_polys = 0
records = []
for ann in coco["annotations"]:
    seg = ann.get("segmentation", [[]])[0]
    xs = seg[0::2]
    ys = seg[1::2]
    if len(xs) < 3 or min(xs) < 0 or max(xs) > 512 or min(ys) < 0 or max(ys) > 512 or ann["area"] <= 0:
        invalid_polys += 1
        continue
    records.append({
        "ann_id": ann["id"],
        "image_id": ann["image_id"],
        "filename": img_id_to_fname[ann["image_id"]],
        "class": cat_id_to_name[ann["category_id"]],
        "area": ann["area"],
        "uncertain": bool(ann.get("attributes", {}).get("uncertain", False)),
    })

df_anns = pd.DataFrame(records)
total_img_pixels = len(coco["images"]) * 512 * 512
fg_pixels = df_anns["area"].sum()
bg_pixels = max(0.0, total_img_pixels - fg_pixels)

audit_rows = []
for cls in [c["name"] for c in coco["categories"]]:
    sub = df_anns[df_anns["class"] == cls]
    cls_area = float(sub["area"].sum())
    audit_rows.append({
        "class": cls,
        "polygons_count": int(len(sub)),
        "polygons_share_%": round(len(sub) / len(df_anns) * 100, 2),
        "images_with_class": int(sub["filename"].nunique()),
        "total_area_px": round(cls_area, 1),
        "mean_area_px": round(float(sub["area"].mean()), 1) if len(sub) > 0 else 0.0,
        "median_area_px": round(float(sub["area"].median()), 1) if len(sub) > 0 else 0.0,
        "uncertain_count": int(sub["uncertain"].sum()),
    })

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(STATS_DIR / "final_dataset_audit.csv", index=False)

print("=== Статистичний аудит датасету (instances_v1.json) ===")
print(f"Всього зображень: {len(coco['images'])} | Порожніх (лише фон): {len(coco['images']) - df_anns['filename'].nunique()}")
print(f"Всього валідних полігонів: {len(df_anns)} | Невалідних: {invalid_polys}")
print(f"Частка пікселів об'єктів (foreground): {fg_pixels / total_img_pixels * 100:.2f}% | Фон: {bg_pixels / total_img_pixels * 100:.2f}%\n")
print(audit_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
colors = ["#4C72B0", "#55A868", "#8172B3", "#DD8452", "#C44E52"]

axes[0].bar(audit_df["class"], audit_df["polygons_count"], color=colors)
axes[0].set_title("Кількість полігонів по класах")
axes[0].set_ylabel("Кількість об'єктів")
axes[0].tick_params(axis="x", rotation=25)
for i, v in enumerate(audit_df["polygons_count"]):
    axes[0].text(i, v + 5, str(v), ha="center", fontsize=9)

axes[1].bar(audit_df["class"], audit_df["total_area_px"] / 1e6, color=colors)
axes[1].set_title("Сумарна площа по класах (млн пікселів)")
axes[1].set_ylabel("Площа (млн пкс)")
axes[1].tick_params(axis="x", rotation=25)
for i, v in enumerate(audit_df["total_area_px"] / 1e6):
    axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(STATS_DIR / "class_distribution.png", dpi=150)
plt.close()

dom_class = (
    df_anns.groupby(["filename", "class"])["area"]
    .sum()
    .reset_index()
    .sort_values("area", ascending=False)
    .drop_duplicates("filename")
    .set_index("filename")["class"]
    .to_dict()
)

manifest_df["dominant_class"] = manifest_df["filename"].map(dom_class).fillna("background_only")

rng = np.random.default_rng(42)
split_map = {}

for cls_name, grp in manifest_df.groupby("dominant_class"):
    fnames = grp["filename"].tolist()
    rng.shuffle(fnames)
    n = len(fnames)
    n_train = max(1, int(round(n * 0.70)))
    n_val = max(0, int(round(n * 0.15)))
    if n >= 3 and n_val == 0:
        n_val = 1
        n_train = max(1, n - 2)
    for fn in fnames[:n_train]:
        split_map[fn] = "train"
    for fn in fnames[n_train : n_train + n_val]:
        split_map[fn] = "val"
    for fn in fnames[n_train + n_val :]:
        split_map[fn] = "test"

manifest_df["split"] = manifest_df["filename"].map(split_map)
manifest_df.to_csv(DATA_DIR / "splits.csv", index=False)

# Зберігаємо окремі COCO JSON для train / val / test
for sp in ["train", "val", "test"]:
    sp_files = set(manifest_df[manifest_df["split"] == sp]["filename"])
    sp_imgs = [img for img in coco["images"] if img["file_name"] in sp_files]
    sp_img_ids = {img["id"] for img in sp_imgs}
    sp_anns = [ann for ann in coco["annotations"] if ann["image_id"] in sp_img_ids]

    with open(ANN_DIR / f"instances_{sp}.json", "w", encoding="utf-8") as f:
        json.dump({
            "info": {"description": f"CDW Dataset v1 - {sp} split", "version": "1.0"},
            "licenses": coco["licenses"],
            "categories": coco["categories"],
            "images": sp_imgs,
            "annotations": sp_anns,
        }, f, ensure_ascii=False, indent=2)

print("\n=== Розподіл вибірок (train / val / test) ===")
split_summary = manifest_df.groupby("split")["filename"].count().reset_index(name="images_count")
split_summary["share_%"] = (split_summary["images_count"] / len(manifest_df) * 100).round(1)
print(split_summary.to_string(index=False))