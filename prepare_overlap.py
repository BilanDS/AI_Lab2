import shutil
from pathlib import Path
import pandas as pd

DATA_DIR = Path("dataset_cdw_v1")
IMG_DIR = DATA_DIR / "images"
OVERLAP_DIR = DATA_DIR / "overlap_30"
OVERLAP_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "manifest.csv")

overlap_df = (
    df.groupby("scene", group_keys=False)
    .apply(lambda g: g.sample(n=6, random_state=42))
    .sort_values("tile_id")
)

for fname in overlap_df["filename"]:
    shutil.copy2(IMG_DIR / fname, OVERLAP_DIR / fname)

overlap_df[["tile_id", "filename", "scene"]].to_csv(DATA_DIR / "overlap_tiles.csv", index=False)
print(f"Скопійовано {len(overlap_df)} спільних плиток у {OVERLAP_DIR}/")