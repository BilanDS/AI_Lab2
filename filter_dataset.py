import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

OUT_DIR = Path("dataset_cdw_v1")
IMG_DIR = OUT_DIR / "images"
MANIFEST_PATH = OUT_DIR / "manifest.csv"

TARGET_PER_SCENE = 30
RANDOM_SEED = 42

df = pd.read_csv(MANIFEST_PATH)
print(f"Початкова кількість плиток: {len(df)}")

def calc_informativeness(img_path):
    """Оцінює деталізацію (дисперсію градієнтів) та відсутність суцільної зелені/чорного."""
    img = cv2.imread(str(img_path))
    if img is None:
        return -1.0
    
    nodata_ratio = np.mean(np.all(img == 0, axis=-1))
    if nodata_ratio > 0.15:
        return -1.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 40)
    green_ratio = np.mean(green_mask)
    if green_ratio > 0.45:
        return -1.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    return laplacian_var * (1.0 - green_ratio)

scores = []
for _, row in df.iterrows():
    p = IMG_DIR / row["filename"]
    scores.append(calc_informativeness(p))

df["info_score"] = scores

selected_dfs = []
np.random.seed(RANDOM_SEED)

for scene_id, group in df.groupby("scene"):
    valid = group[group["info_score"] > 0].sort_values(by="info_score", ascending=False)
    top_pool = valid.head(TARGET_PER_SCENE * 3)  # беремо пул із 90 найкращих
    
    n_take = min(TARGET_PER_SCENE, len(top_pool))
    chosen = top_pool.sample(n=n_take, random_state=RANDOM_SEED)
    selected_dfs.append(chosen)
    print(f"  {scene_id}: з {len(group)} плиток відібрано {n_take} найкращих")

df_final = pd.concat(selected_dfs).drop(columns=["info_score"]).sort_values("tile_id")

keep_filenames = set(df_final["filename"])
removed_count = 0
for img_file in IMG_DIR.glob("*.png"):
    if img_file.name not in keep_filenames:
        os.remove(img_file)
        removed_count += 1

df_final.to_csv(MANIFEST_PATH, index=False)

print("=" * 55)
print(f"Видалено зайвих плиток: {removed_count}")
print(f"Залишилося у dataset_cdw_v1/images/: {len(df_final)} плиток")
print("Файл manifest.csv успішно оновлено!")