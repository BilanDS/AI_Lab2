from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
ANN_DIR = DATA_DIR / "annotations"
STATS_DIR = DATA_DIR / "stats"

with open(ANN_DIR / "instances_v1.json", "r", encoding="utf-8") as f:
    coco = json.load(f)

manifest_df = pd.read_csv(DATA_DIR / "manifest.csv")
splits_df = pd.read_csv(DATA_DIR / "splits.csv")
audit_df = pd.read_csv(STATS_DIR / "final_dataset_audit.csv")

img_id_to_fname = {img["id"]: img["file_name"] for img in coco["images"]}
ann_counts_by_fname = {}
for ann in coco["annotations"]:
    fn = img_id_to_fname[ann["image_id"]]
    ann_counts_by_fname[fn] = ann_counts_by_fname.get(fn, 0) + 1

splits_df["polygons_count"] = splits_df["filename"].map(ann_counts_by_fname).fillna(0).astype(int)
scene_col = "scene_id" if "scene_id" in splits_df.columns else None
if scene_col is None:
    splits_df["scene_id"] = splits_df["filename"].apply(lambda x: "_".join(x.split("_")[:2]))
    scene_col = "scene_id"

scene_stats = (
    splits_df.groupby(scene_col)
    .agg(
        tiles_count=("filename", "count"),
        polygons_count=("polygons_count", "sum"),
        train_tiles=("split", lambda s: (s == "train").sum()),
        val_tiles=("split", lambda s: (s == "val").sum()),
        test_tiles=("split", lambda s: (s == "test").sum()),
    )
    .reset_index()
)
scene_stats.to_csv(STATS_DIR / "scene_distribution.csv", index=False)

print("=== Статистика зразків по сценах ===")
print(scene_stats.to_string(index=False))

hash_lines = []
all_files = sorted([p for p in DATA_DIR.rglob("*") if p.is_file() and p.name != "checksums_sha256.txt"])

for fp in all_files:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    rel_path = fp.relative_to(DATA_DIR).as_posix()
    hash_lines.append(f"{h.hexdigest()}  {rel_path}")

checksum_file = DATA_DIR / "checksums_sha256.txt"
checksum_file.write_text("\n".join(hash_lines) + "\n", encoding="utf-8")

card_text = """# Картка набору даних: CDW UAV Segmentation Dataset v1.0

| Поле картки | Опис параметрів набору даних |
| :--- | :--- |
| **Назва та версія** | `dataset_cdw_v1` (версія `v1.0`, інструкція розмітки `v1.1`) |
| **Мотивація створення** | Автоматизований моніторинг та семантична сегментація будівельних відходів (CDW) на ортофотопланах БПЛА для задач циркулярної економіки та оцінки обсягів вторинної сировини |
| **Склад набору** | 150 RGB-тайлів формату PNG ($512 \\times 512$ пікселів), 706 векторних полігонів у форматі COCO JSON, 5 цільових класів (`mineral_waste`, `wood`, `metal`, `mixed_waste`, `machinery_containers`) + неявний фон |
| **Процес збирання** | Завантаження 5 відкритих аерофотознімків високої роздільної здатності з платформи OpenAerialMap (`raw_scenes/`), нарізка без перекриття на тайли $512 \\times 512$ пкс, фільтрація порожніх/однорідних кадрів та стратифікований відбір по 30 тайлів зі сцени |
| **Процес анотування** | Локальний гібридний пайплайн: текстурно-спектральна пре-анотація з ручною перевіркою у середовищі LabelMe (`instances_annotator1.json`), незалежний контроль на 30 спільних плитках (`instances_annotator2.json`, $\\text{mIoU}=0.2800$, $\\text{mDice}=0.4136$) та автоматичний арбітраж (`instances_v1.json`) |
| **Розбиття вибірки** | Стратифіковане за домінуючим класом (`seed=42`, `splits.csv`): `train` — 105 зображень (70.0%), `val` — 22 зображення (14.7%), `test` — 23 зображення (15.3%) |
| **Ліцензія** | CC BY 4.0 (відповідно до умов відкритих даних OpenAerialMap) |
| **Обмеження** | Обмежена географічна різноманітність (5 базових сцен), природний дисбаланс класів (переважання `mineral_waste` та `mixed_waste`, дефіцит `machinery_containers` — 0.85%), похибки меж лінійних та затінених об'єктів |
"""
(DATA_DIR / "DATASET_CARD.md").write_text(card_text, encoding="utf-8")

print(f"\nЗгенеровано DATASET_CARD.md та зафіксовано SHA-256 хешсуми для {len(hash_lines)} файлів у {checksum_file}.")
print(f"Приклад хешу (instances_v1.json): {[line for line in hash_lines if 'instances_v1.json' in line][0]}")