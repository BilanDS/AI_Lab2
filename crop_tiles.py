import glob
import hashlib
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

TILE_SIZE = 512
OVERLAP = 64
STEP = TILE_SIZE - OVERLAP
MAX_NODATA_RATIO = 0.35

OUT_DIR = Path("dataset_cdw_v1")
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def select_rois_for_scene(filepath):
    """Відкриває прев'ю сцени із назвою файлу у заголовку та дозволяє виділити ROI мишкою."""
    filename = os.path.basename(filepath)
    with rasterio.open(filepath) as src:
        orig_w, orig_h = src.width, src.height
        scale = 1200 / max(orig_w, orig_h)
        disp_w = max(1, int(orig_w * scale))
        disp_h = max(1, int(orig_h * scale))

        preview = src.read(
            [1, 2, 3],
            out_shape=(3, disp_h, disp_w),
            resampling=Resampling.bilinear,
        )
        preview = np.transpose(preview, (1, 2, 0))

    rois_px = []
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(preview)
    ax.set_title(
        f"ФАЙЛ: {filename} ({orig_w}x{orig_h} пкс)\n"
        "Виділіть мишкою робочу зону (можна кілька). Закрийте вікно (X) для нарізки.",
        fontsize=11,
        fontweight="bold",
        color="darkblue",
    )

    def onselect(eclick, erelease):
        x1, y1 = int(eclick.xdata / scale), int(eclick.ydata / scale)
        x2, y2 = int(erelease.xdata / scale), int(erelease.ydata / scale)
        xmin, xmax = max(0, min(x1, x2)), min(orig_w, max(x1, x2))
        ymin, ymax = max(0, min(y1, y2)), min(orig_h, max(y1, y2))

        if (xmax - xmin) >= TILE_SIZE and (ymax - ymin) >= TILE_SIZE:
            rois_px.append((xmin, ymin, xmax, ymax))
            rect = plt.Rectangle(
                (xmin * scale, ymin * scale),
                (xmax - xmin) * scale,
                (ymax - ymin) * scale,
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
            ax.add_patch(rect)
            fig.canvas.draw()
            print(f"  + Додано зону #{len(rois_px)}: x=[{xmin}..{xmax}], y=[{ymin}..{ymax}]")
        else:
            print(f"  ! Зона замала (має бути мінімум {TILE_SIZE}x{TILE_SIZE} пкс у повному масштабі)")

    selector = RectangleSelector(
        ax,
        onselect,
        useblit=True,
        button=[1],
        minspanx=10,
        minspany=10,
        spancoords="pixels",
        interactive=False,
    )
    plt.tight_layout()
    plt.show()
    return rois_px


files = sorted(glob.glob("raw_scenes/*.tif*"))
if not files:
    raise FileNotFoundError("У папці raw_scenes немає .tif файлів!")

manifest_rows = []
print(f"Знайдено сцен: {len(files)}. Починаємо інтерактивний вибір зон...\n")

for idx, filepath in enumerate(files, 1):
    filename = os.path.basename(filepath)
    scene_id = f"scene_{idx:02d}"
    print(f"[{idx}/{len(files)}] Відкриваємо {filename} (буде записано як {scene_id})...")

    rois = select_rois_for_scene(filepath)
    if not rois:
        print(f"  Пропущено {filename} (жодної зони не виділено).\n")
        continue

    with rasterio.open(filepath) as src:
        gsd_m = round(abs(src.transform.a), 4)
        crs = str(src.crs)
        tile_counter = 0

        for roi_idx, (xmin, ymin, xmax, ymax) in enumerate(rois):
            roi_w = xmax - xmin
            roi_h = ymax - ymin

            window = Window(xmin, ymin, roi_w, roi_h)
            crop = src.read([1, 2, 3], window=window)
            crop = np.transpose(crop, (1, 2, 0))

            ys = sorted(set(range(0, max(roi_h - TILE_SIZE, 0), STEP)) | {max(roi_h - TILE_SIZE, 0)})
            xs = sorted(set(range(0, max(roi_w - TILE_SIZE, 0), STEP)) | {max(roi_w - TILE_SIZE, 0)})

            for y0 in ys:
                for x0 in xs:
                    tile = crop[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE]
                    if tile.shape[0] < TILE_SIZE or tile.shape[1] < TILE_SIZE:
                        continue

                    nodata_mask = np.all(tile == 0, axis=-1)
                    if np.mean(nodata_mask) > MAX_NODATA_RATIO:
                        continue

                    abs_x0 = xmin + x0
                    abs_y0 = ymin + y0

                    tile_id = f"{scene_id}_t{tile_counter:03d}"
                    tile_filename = f"{tile_id}.png"
                    tile_path = IMG_DIR / tile_filename

                    Image.fromarray(tile.astype(np.uint8)).save(tile_path)

                    cx_px, cy_px = abs_x0 + TILE_SIZE / 2, abs_y0 + TILE_SIZE / 2
                    geo_x, geo_y = src.xy(cy_px, cx_px)

                    manifest_rows.append({
                        "tile_id": tile_id,
                        "filename": tile_filename,
                        "scene": scene_id,
                        "orig_file": filename,
                        "source": "OpenAerialMap",
                        "sensor": "UAV RGB",
                        "gsd_m": gsd_m,
                        "date": "2022-2024",
                        "crs": crs,
                        "x0_px": abs_x0,
                        "y0_px": abs_y0,
                        "center_x": round(geo_x, 2),
                        "center_y": round(geo_y, 2),
                        "license": "CC BY 4.0",
                        "sha256": get_sha256(tile_path),
                    })
                    tile_counter += 1

    print(f"  -> {scene_id} ({filename}): нарізано {tile_counter} плиток.\n")

df_manifest = pd.DataFrame(manifest_rows)
df_manifest.to_csv(OUT_DIR / "manifest.csv", index=False)
print("=" * 55)
print(f"ГОТОВО! Всього плиток збережено: {len(df_manifest)}")
if not df_manifest.empty:
    print("\nРозподіл плиток по сценах:")
    print(df_manifest["scene"].value_counts().sort_index())